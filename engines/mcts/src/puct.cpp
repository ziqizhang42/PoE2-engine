#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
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

// What a simulation found at the position it reached.
struct Judgement {
  // Player one's chance of winning.
  double player_one_win = 0.0;
  // A finished game with a final margin of 0 after the handicap.
  bool draw = false;
};

class PuctSearch final {
 public:
  // Continues the tree of the previous root if it holds the root, and otherwise starts a new one.
  PuctSearch(std::vector<PuctNode>& nodes, std::size_t capacity, const SearchOptions& options,
             const Position& root, int handicap_half_points,
             const std::optional<Position>& previous_root)
      : nodes_{nodes},
        capacity_{capacity},
        options_{options},
        net_{*options.mcts_net},
        root_{root},
        handicap_half_points_{handicap_half_points} {
    const std::optional<std::uint32_t> reused =
        previous_root.has_value() ? node_of(*previous_root) : std::nullopt;
    if (!reused.has_value()) {
      nodes_.clear();
      nodes_.push_back(PuctNode{});
      return;
    }
    make_root(*reused);
    reused_visits_ = nodes_.front().visits;
    best_child_ = most_visited_child(0);
  }

  [[nodiscard]] std::uint64_t simulations() const noexcept { return simulations_; }

  [[nodiscard]] std::uint64_t reused_visits() const noexcept { return reused_visits_; }

  [[nodiscard]] std::uint64_t depth_sum() const noexcept { return depth_sum_; }

  // Returns whether the simulation made another move the most visited at the root.
  bool run_simulation() {
    if (capacity_ - nodes_.size() < static_cast<std::size_t>(kCellCount) && can_make_room_) {
      make_room();
    }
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
    depth_sum_ += length - 1;
    selective_depth_ = std::max(selective_depth_, length - 1);
    return length > 1 && make_best_if_most_visited(path[1]);
  }

  [[nodiscard]] SearchResult result() const {
    SearchResult result{.simulations = simulations_,
                        .reused_visits = reused_visits_,
                        .tree_nodes = nodes_.size(),
                        .prunings = prunings_};
    if (simulations_ > 0) {
      result.average_depth = static_cast<double>(depth_sum_) / static_cast<double>(simulations_);
      result.selective_depth = static_cast<int>(selective_depth_);
    }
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
          .draw_rate = static_cast<double>(node.draws) / static_cast<double>(node.visits),
          .principal_variation = principal_variation(child),
      });
    }
    std::ranges::sort(result.root_moves, [](const RootMove& left, const RootMove& right) {
      if (left.visits != right.visits) {
        return left.visits > right.visits;
      }
      return square_index(left.move.square) < square_index(right.move.square);
    });

    if (!result.root_moves.empty()) {
      result.best_move = result.root_moves.front().move;
      result.principal_variation = result.root_moves.front().principal_variation;
    } else if (root.child_count != 0) {
      result.best_move = move_of(nodes_[highest_prior_child(root)]);
    } else {
      result.best_move = Move{.square = square_from_index(std::countr_zero(root_.legal_moves()))};
    }
    return result;
  }

 private:
  // The node of the root in the tree of the previous root, reached by the moves between them in
  // any order the tree holds; of several, the most visited, and of those the first.
  [[nodiscard]] std::optional<std::uint32_t> node_of(const Position& previous_root) const {
    const std::optional<std::array<Bitboard, 2>> added = detail::stones_added(previous_root, root_);
    if (!added.has_value()) {
      return std::nullopt;
    }
    std::optional<std::uint32_t> found;
    find(0, previous_root.side_to_move(), *added, found);
    return found;
  }

  void find(std::uint32_t node, Player mover, const std::array<Bitboard, 2>& left,
            std::optional<std::uint32_t>& found) const {
    if (left[0] == 0 && left[1] == 0) {
      if (!found.has_value() || nodes_[node].visits > nodes_[*found].visits) {
        found = node;
      }
      return;
    }
    const std::size_t stones = detail::stone_index(mover);
    const PuctNode& parent = nodes_[node];
    for (std::uint32_t child = parent.first_child; child < end_of_children(parent); ++child) {
      const Bitboard stone = Bitboard{1} << nodes_[child].move_index;
      if ((left[stones] & stone) != 0) {
        std::array<Bitboard, 2> rest = left;
        rest[stones] &= ~stone;
        find(child, opponent(mover), rest, found);
      }
    }
  }

  // Keeps the subtree of a node, which becomes the root, and moves it to the front of the tree in
  // its order; the children of a node stay together, after it.
  void make_root(std::uint32_t root) {
    if (root == 0) {
      return;
    }
    const auto size = static_cast<std::uint32_t>(nodes_.size());
    detail::KeptNodes kept{size};
    kept.keep(root);
    for (std::uint32_t index = root; index < size; ++index) {
      const PuctNode& node = nodes_[index];
      if (!kept.kept(index)) {
        continue;
      }
      for (std::uint32_t child = node.first_child; child < end_of_children(node); ++child) {
        kept.keep(child);
      }
    }
    kept.count();
    for (std::uint32_t index = root; index < size; ++index) {
      if (!kept.kept(index)) {
        continue;
      }
      PuctNode node = nodes_[index];
      if (node.child_count != 0) {
        node.first_child = kept.new_index(node.first_child);
      }
      nodes_[kept.new_index(index)] = node;
    }
    nodes_.resize(kept.size());
  }

  // Removes the children of the nodes with fewer visits than pruning_threshold() chooses, and the
  // subtrees below them, so that the tree has room again for a position's children. Such a node
  // keeps its own results, and the next simulation that reaches it judges it again and adds its
  // children anew. The root's children stay, and the kept children of a node stay together, in
  // square order.
  void make_room() {
    const auto size = static_cast<std::uint32_t>(nodes_.size());
    detail::ChildrenByVisits children_by_visits{};
    for (std::uint32_t parent = 1; parent < size; ++parent) {
      children_by_visits[static_cast<std::size_t>(std::bit_width(nodes_[parent].visits))] +=
          nodes_[parent].child_count;
    }
    const std::uint64_t threshold = detail::pruning_threshold(children_by_visits, size);
    if (threshold == 0) {
      can_make_room_ = false;
      return;
    }

    detail::KeptNodes kept{size};
    kept.keep(0);
    for (std::uint32_t parent = 0; parent < size; ++parent) {
      const PuctNode& node = nodes_[parent];
      if (parent != 0 && node.visits < threshold) {
        continue;
      }
      for (std::uint32_t child = node.first_child; child < end_of_children(node); ++child) {
        kept.keep(child);
      }
    }
    kept.count();

    // A node moves down only over removed nodes, all before it.
    for (std::uint32_t index = 0; index < size; ++index) {
      if (!kept.kept(index)) {
        continue;
      }
      PuctNode node = nodes_[index];
      if (node.child_count != 0) {
        if (index != 0 && node.visits < threshold) {
          node.first_child = kNoNode;
          node.child_count = 0;
        } else {
          node.first_child = kept.new_index(node.first_child);
        }
      }
      nodes_[kept.new_index(index)] = node;
    }
    nodes_.resize(kept.size());
    if (best_child_ != kNoNode) {
      best_child_ = kept.new_index(best_child_);
    }
    ++prunings_;
  }

  // Only the child a simulation went through gained a visit, so only it can have become the most
  // visited. Children lie in square order, so of equal visits the lower index is the lower square.
  [[nodiscard]] bool make_best_if_most_visited(std::uint32_t child) noexcept {
    if (child == best_child_) {
      return false;
    }
    if (best_child_ != kNoNode &&
        (nodes_[child].visits < nodes_[best_child_].visits ||
         (nodes_[child].visits == nodes_[best_child_].visits && child > best_child_))) {
      return false;
    }
    best_child_ = child;
    return true;
  }

  [[nodiscard]] std::vector<Move> principal_variation(std::uint32_t child) const {
    std::vector<Move> line;
    for (std::uint32_t node = child; node != kNoNode; node = most_visited_child(node)) {
      line.push_back(move_of(nodes_[node]));
    }
    return line;
  }

  [[nodiscard]] static std::uint32_t end_of_children(const PuctNode& node) noexcept {
    return node.child_count == 0 ? node.first_child : node.first_child + node.child_count;
  }

  // A finished game by its result, any other position by the net's value. The first time a
  // position is reached, its children are added with the net's priors, if the tree has room for
  // all of them; a position whose children did not fit is judged again by the net each time.
  [[nodiscard]] Judgement judge_and_expand(std::uint32_t node, const Position& position) {
    const Bitboard legal_moves = position.legal_moves();
    if (legal_moves == 0) {
      const Score margin = final_margin(position, handicap_half_points_);
      return Judgement{.player_one_win = win_value(margin), .draw = margin == 0};
    }

    NetOutput output;
    net_.evaluate(std::span{&position, 1}, std::span{&output, 1}, handicap_half_points_);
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
    return Judgement{.player_one_win =
                         position.side_to_move() == Player::kOne ? chance : 1.0 - chance};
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

  void back_up(std::span<const std::uint32_t> path, const Judgement& judgement) noexcept {
    Player mover = opponent(root_.side_to_move());
    for (const std::uint32_t index : path) {
      PuctNode& node = nodes_[index];
      ++node.visits;
      node.win_sum +=
          mover == Player::kOne ? judgement.player_one_win : 1.0 - judgement.player_one_win;
      if (judgement.draw) {
        ++node.draws;
      }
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
  int handicap_half_points_;
  std::uint64_t simulations_ = 0;
  std::uint64_t reused_visits_ = 0;
  std::uint64_t depth_sum_ = 0;
  std::size_t selective_depth_ = 0;
  std::uint32_t best_child_ = kNoNode;
  std::uint64_t prunings_ = 0;
  bool can_make_room_ = true;
};

}  // namespace

SearchResult search_puct(std::vector<PuctNode>& nodes, std::size_t capacity,
                         const SearchOptions& options, const Position& root,
                         int handicap_half_points, const std::optional<Position>& previous_root,
                         const Budget& budget, const ProgressSink& progress) {
  PuctSearch tree{nodes, capacity, options, root, handicap_half_points, previous_root};
  return run_search(tree, budget, progress);
}

}  // namespace poe2::mcts::detail
