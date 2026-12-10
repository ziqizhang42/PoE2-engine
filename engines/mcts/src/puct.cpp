#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "poe2/mcts/net.hpp"
#include "poe2/mcts/search.hpp"
#include "search_internal.hpp"

namespace poe2::mcts::detail {

namespace {

[[nodiscard]] Move move_of(const PuctNode& node) noexcept {
  return Move{.square = square_from_index(node.move_index)};
}

class PuctSearch final {
 public:
  PuctSearch(std::vector<PuctNode>& nodes, std::size_t capacity, const SearchOptions& options,
             const Position& root)
      : nodes_{nodes},
        capacity_{capacity},
        options_{options},
        net_{*options.mcts_net},
        root_{root} {
    nodes_.clear();
    nodes_.push_back(PuctNode{});
  }

  [[nodiscard]] std::uint64_t simulations() const noexcept { return simulations_; }

  void run_simulation() {
    Position position = root_;
    std::array<std::uint32_t, kCellCount + 1> path{};
    std::size_t length = 0;
    std::uint32_t node = 0;
    path[length++] = node;

    MoveUndo undo;
    while (nodes_[node].child_count != 0) {
      node = select_child(node);
      position.make_move_unchecked(nodes_[node].move_index, undo);
      path[length++] = node;
    }

    back_up(std::span{path}.first(length), judge_and_expand(node, position));
    ++simulations_;
  }

  [[nodiscard]] SearchResult result() const {
    SearchResult result{.simulations = simulations_, .tree_nodes = nodes_.size()};
    const PuctNode& root = nodes_.front();
    for (std::uint32_t child = root.first_child; child < end_of_children(root); ++child) {
      const PuctNode& node = nodes_[child];
      if (node.visits == 0) {
        continue;
      }
      result.root_moves.push_back(RootMove{
          .move = move_of(node),
          .visits = node.visits,
          .win_rate = node.win_sum / static_cast<double>(node.visits),
      });
    }
    std::ranges::sort(result.root_moves, [](const RootMove& left, const RootMove& right) {
      if (left.visits != right.visits) {
        return left.visits > right.visits;
      }
      return square_index(left.move.square) < square_index(right.move.square);
    });

    for (std::uint32_t node = most_visited_child(0); node != kNoNode;
         node = most_visited_child(node)) {
      result.principal_variation.push_back(move_of(nodes_[node]));
    }

    if (!result.root_moves.empty()) {
      result.best_move = result.root_moves.front().move;
    } else if (root.child_count != 0) {
      result.best_move = move_of(nodes_[highest_prior_child(root)]);
    } else {
      result.best_move = Move{.square = square_from_index(std::countr_zero(root_.legal_moves()))};
    }
    return result;
  }

 private:
  [[nodiscard]] static std::uint32_t end_of_children(const PuctNode& node) noexcept {
    return node.child_count == 0 ? node.first_child : node.first_child + node.child_count;
  }

  // Player one's chance of winning from the position a simulation reached. The first time a
  // position is reached, its children are added with the net's priors, if the tree has room for
  // all of them; a position whose children did not fit is judged again by the net each time.
  [[nodiscard]] double judge_and_expand(std::uint32_t node, const Position& position) {
    const Bitboard legal_moves = position.legal_moves();
    if (legal_moves == 0) {
      return win_value(final_margin(position));
    }

    NetOutput output;
    net_.evaluate(std::span{&position, 1}, std::span{&output, 1});
    const auto children = static_cast<std::size_t>(std::popcount(legal_moves));
    if (children <= capacity_ - nodes_.size()) {
      const std::array<float, kCellCount> priors = policy_priors(output, legal_moves);
      nodes_[node].first_child = static_cast<std::uint32_t>(nodes_.size());
      nodes_[node].child_count = static_cast<std::uint8_t>(children);
      for (Bitboard squares = legal_moves; squares != 0; squares &= squares - 1) {
        const int square = std::countr_zero(squares);
        nodes_.push_back(PuctNode{.prior = priors[static_cast<std::size_t>(square)],
                                  .move_index = static_cast<std::uint8_t>(square)});
      }
    }

    const double chance = value_win_chance(output.value_logit);
    return position.side_to_move() == Player::kOne ? chance : 1.0 - chance;
  }

  // A node with children has been visited at least once: by the simulation that added them.
  [[nodiscard]] std::uint32_t select_child(std::uint32_t parent) const noexcept {
    const PuctNode& node = nodes_[parent];
    const auto parent_visits = static_cast<double>(node.visits);
    const double exploration = options_.puct * std::sqrt(parent_visits);
    const double first_play = 1.0 - (node.win_sum / parent_visits) - options_.first_play_reduction;

    std::uint32_t best = node.first_child;
    double best_value = -std::numeric_limits<double>::infinity();
    for (std::uint32_t child = node.first_child; child < end_of_children(node); ++child) {
      const PuctNode& candidate = nodes_[child];
      const auto visits = static_cast<double>(candidate.visits);
      const double mean = candidate.visits == 0 ? first_play : candidate.win_sum / visits;
      const double value = mean + (exploration * candidate.prior / (1.0 + visits));
      if (value > best_value) {
        best = child;
        best_value = value;
      }
    }
    return best;
  }

  void back_up(std::span<const std::uint32_t> path, double player_one_win) noexcept {
    Player mover = opponent(root_.side_to_move());
    for (const std::uint32_t index : path) {
      PuctNode& node = nodes_[index];
      ++node.visits;
      node.win_sum += mover == Player::kOne ? player_one_win : 1.0 - player_one_win;
      mover = opponent(mover);
    }
  }

  // Children lie in square order, so the first of equal visits has the lower square index.
  [[nodiscard]] std::uint32_t most_visited_child(std::uint32_t parent) const noexcept {
    const PuctNode& node = nodes_[parent];
    std::uint32_t best = kNoNode;
    for (std::uint32_t child = node.first_child; child < end_of_children(node); ++child) {
      if (nodes_[child].visits > 0 &&
          (best == kNoNode || nodes_[child].visits > nodes_[best].visits)) {
        best = child;
      }
    }
    return best;
  }

  [[nodiscard]] std::uint32_t highest_prior_child(const PuctNode& node) const noexcept {
    std::uint32_t best = node.first_child;
    for (std::uint32_t child = node.first_child; child < end_of_children(node); ++child) {
      if (nodes_[child].prior > nodes_[best].prior) {
        best = child;
      }
    }
    return best;
  }

  std::vector<PuctNode>& nodes_;
  std::size_t capacity_;
  const SearchOptions& options_;
  const MctsNet& net_;
  const Position& root_;
  std::uint64_t simulations_ = 0;
};

}  // namespace

SearchResult search_puct(std::vector<PuctNode>& nodes, std::size_t capacity,
                         const SearchOptions& options, const Position& root, const Budget& budget) {
  PuctSearch tree{nodes, capacity, options, root};
  while (!budget.exhausted(tree.simulations())) {
    tree.run_simulation();
  }
  return tree.result();
}

}  // namespace poe2::mcts::detail
