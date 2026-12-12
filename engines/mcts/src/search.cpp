#include "poe2/mcts/search.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "poe2/mcts/net.hpp"
#include "poe2/minimax/evaluation.hpp"
#include "search_internal.hpp"

namespace poe2::mcts {

static_assert(kMarginUnitsPerHalfPoint == minimax::kPatternGainScale);

namespace {

using detail::Budget;
using detail::final_margin;
using detail::Random;
using detail::run_search;
using detail::win_value;

// What a simulation found, for player one.
struct Outcome {
  double win = 0.0;
  // In margin units.
  std::int64_t margin = 0;
  // Whether the game is known to end in a draw.
  bool draw = false;
};

[[nodiscard]] Outcome outcome_of_final_margin(Score margin) noexcept {
  const std::int64_t units = std::int64_t{margin} * kMarginUnitsPerHalfPoint;
  return Outcome{.win = win_value(units), .margin = units, .draw = units == 0};
}

[[nodiscard]] int random_square(Bitboard squares, Random& random) noexcept {
  for (std::uint32_t skip = random.below(static_cast<std::uint32_t>(std::popcount(squares)));
       skip > 0; --skip) {
    squares &= squares - 1;
  }
  return std::countr_zero(squares);
}

// Plays uniformly random moves to the end of the game and returns player one's final margin.
[[nodiscard]] Score play_out(Position position, Random& random) noexcept {
  std::array<std::uint8_t, kCellCount> squares{};
  std::uint32_t count = 0;
  for (Bitboard empty = position.legal_moves(); empty != 0; empty &= empty - 1) {
    squares[count] = static_cast<std::uint8_t>(std::countr_zero(empty));
    ++count;
  }

  MoveUndo undo;
  for (std::uint32_t played = 0; played < count; ++played) {
    std::swap(squares[played], squares[played + random.below(count - played)]);
    position.make_move_unchecked(squares[played], undo);
  }
  return final_margin(position);
}

[[nodiscard]] Move move_of(const TreeNode& node) noexcept {
  return Move{.square = square_from_index(node.move_index)};
}

class TreeSearch final {
 public:
  // Continues the tree of the previous root if it holds the root, and otherwise starts a new one.
  TreeSearch(std::vector<TreeNode>& nodes, std::size_t capacity, const SearchOptions& options,
             const minimax::PatternGainTables& net, const Position& root, int handicap_half_points,
             const std::optional<Position>& previous_root)
      : nodes_{nodes},
        capacity_{capacity},
        options_{options},
        net_{net},
        root_{root},
        random_{options.seed ^ root.hash()},
        handicap_shift_{kPlayerTwoHandicapHalfPoints - handicap_half_points} {
    const std::optional<std::uint32_t> reused =
        previous_root.has_value() ? node_of(*previous_root) : std::nullopt;
    if (!reused.has_value()) {
      nodes_.clear();
      nodes_.push_back(TreeNode{.untried_moves = root.legal_moves()});
      return;
    }
    make_root(*reused);
    reused_visits_ = nodes_.front().visits;
    best_child_ = most_visited_child(0);
  }

  [[nodiscard]] std::uint64_t simulations() const noexcept { return simulations_; }

  [[nodiscard]] std::uint64_t reused_visits() const noexcept { return reused_visits_; }

  // Returns whether the simulation made another move the most visited at the root.
  bool run_simulation() {
    if (nodes_.size() >= capacity_ && can_make_room_) {
      make_room();
    }
    Position position = root_;
    std::array<std::uint32_t, kCellCount + 1> path{};
    std::size_t length = 0;
    std::uint32_t node = 0;
    path[length++] = node;

    MoveUndo undo;
    while (nodes_[node].untried_moves == 0 && nodes_[node].first_child != kNoNode) {
      node = select_child(node);
      position.make_move_unchecked(nodes_[node].move_index, undo);
      path[length++] = node;
    }
    if (nodes_[node].untried_moves != 0 && nodes_.size() < capacity_) {
      node = expand(node, position);
      path[length++] = node;
    }

    const Outcome outcome = judge(position);
    lowest_margin_ = std::min(lowest_margin_, outcome.margin);
    highest_margin_ = std::max(highest_margin_, outcome.margin);
    back_up(std::span{path}.first(length), outcome);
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
      result.lowest_margin = half_points(lowest_margin_);
      result.highest_margin = half_points(highest_margin_);
      result.average_depth = static_cast<double>(depth_sum_) / static_cast<double>(simulations_);
      result.selective_depth = static_cast<int>(selective_depth_);
    }

    for (std::uint32_t child = nodes_.front().first_child; child != kNoNode;
         child = nodes_[child].next_sibling) {
      const TreeNode& node = nodes_[child];
      const auto visits = static_cast<double>(node.visits);
      result.root_moves.push_back(RootMove{
          .move = move_of(node),
          .visits = node.visits,
          .win_rate = node.win_sum / visits,
          .draw_rate = static_cast<double>(node.draws) / visits,
          .mean_margin = half_points(node.margin_sum) / visits,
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
    } else {
      result.best_move = Move{.square = square_from_index(std::countr_zero(root_.legal_moves()))};
    }
    return result;
  }

 private:
  // The node of the root in the tree of the previous root, reached by the moves between them in
  // any order the tree holds; of several, the most visited.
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
      if (!found.has_value() || visited_more(node, *found)) {
        found = node;
      }
      return;
    }
    const std::size_t stones = detail::stone_index(mover);
    for (std::uint32_t child = nodes_[node].first_child; child != kNoNode;
         child = nodes_[child].next_sibling) {
      const Bitboard stone = Bitboard{1} << nodes_[child].move_index;
      if ((left[stones] & stone) != 0) {
        std::array<Bitboard, 2> rest = left;
        rest[stones] &= ~stone;
        find(child, opponent(mover), rest, found);
      }
    }
  }

  // Keeps the subtree of a node, which becomes the root, and moves it to the front of the tree in
  // its order; a child still lies after its parent.
  void make_root(std::uint32_t root) {
    if (root == 0) {
      return;
    }
    const auto size = static_cast<std::uint32_t>(nodes_.size());
    detail::KeptNodes kept{size};
    kept.keep(root);
    for (std::uint32_t index = root; index < size; ++index) {
      if (!kept.kept(index)) {
        continue;
      }
      for (std::uint32_t child = nodes_[index].first_child; child != kNoNode;
           child = nodes_[child].next_sibling) {
        kept.keep(child);
      }
    }
    kept.count();
    for (std::uint32_t index = root; index < size; ++index) {
      if (!kept.kept(index)) {
        continue;
      }
      TreeNode node = nodes_[index];
      if (node.first_child != kNoNode) {
        node.first_child = kept.new_index(node.first_child);
      }
      if (index == root || node.next_sibling == kNoNode) {
        node.next_sibling = kNoNode;
      } else {
        node.next_sibling = kept.new_index(node.next_sibling);
      }
      nodes_[kept.new_index(index)] = node;
    }
    nodes_.resize(kept.size());
  }

  // Removes the subtrees below the nodes with fewer visits than pruning_threshold() chooses, which
  // keep their own results and whose moves become untried again, so that a full tree keeps growing
  // where the search goes. The root's children stay. A tree whose nodes below them all have no
  // children cannot make room, and cannot change shape again.
  void make_room() {
    const auto size = static_cast<std::uint32_t>(nodes_.size());
    detail::ChildrenByVisits children_by_visits{};
    for (std::uint32_t parent = 1; parent < size; ++parent) {
      std::uint64_t children = 0;
      for (std::uint32_t child = nodes_[parent].first_child; child != kNoNode;
           child = nodes_[child].next_sibling) {
        ++children;
      }
      children_by_visits[static_cast<std::size_t>(std::bit_width(nodes_[parent].visits))] +=
          children;
    }
    const std::uint64_t threshold = detail::pruning_threshold(children_by_visits, size);
    if (threshold == 0) {
      can_make_room_ = false;
      return;
    }

    detail::KeptNodes kept{size};
    kept.keep(0);
    for (std::uint32_t parent = 0; parent < size; ++parent) {
      if (parent != 0 && nodes_[parent].visits < threshold) {
        continue;
      }
      for (std::uint32_t child = nodes_[parent].first_child; child != kNoNode;
           child = nodes_[child].next_sibling) {
        kept.keep(child);
      }
    }
    kept.count();

    // A node moves down only over removed nodes, all before it, and its children lie after it, so
    // they are still in place when it is moved.
    for (std::uint32_t index = 0; index < size; ++index) {
      if (!kept.kept(index)) {
        continue;
      }
      TreeNode node = nodes_[index];
      if (index != 0 && node.visits < threshold) {
        for (std::uint32_t child = node.first_child; child != kNoNode;
             child = nodes_[child].next_sibling) {
          node.untried_moves |= Bitboard{1} << nodes_[child].move_index;
        }
        node.first_child = kNoNode;
      } else if (node.first_child != kNoNode) {
        node.first_child = kept.new_index(node.first_child);
      }
      if (node.next_sibling != kNoNode) {
        node.next_sibling = kept.new_index(node.next_sibling);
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
  // visited, in the order of the result's moves.
  [[nodiscard]] bool make_best_if_most_visited(std::uint32_t child) noexcept {
    if (child == best_child_) {
      return false;
    }
    if (best_child_ != kNoNode && !visited_more(child, best_child_)) {
      return false;
    }
    best_child_ = child;
    return true;
  }

  [[nodiscard]] bool visited_more(std::uint32_t left, std::uint32_t right) const noexcept {
    const TreeNode& first = nodes_[left];
    const TreeNode& second = nodes_[right];
    return first.visits > second.visits ||
           (first.visits == second.visits && first.move_index < second.move_index);
  }

  [[nodiscard]] std::vector<Move> principal_variation(std::uint32_t child) const {
    std::vector<Move> line;
    for (std::uint32_t node = child; node != kNoNode; node = most_visited_child(node)) {
      line.push_back(move_of(nodes_[node]));
    }
    return line;
  }

  [[nodiscard]] static double half_points(std::int64_t margin) noexcept {
    return static_cast<double>(margin) / kMarginUnitsPerHalfPoint;
  }

  [[nodiscard]] Outcome judge(const Position& position) {
    if (options_.value == Value::kPlayout) {
      return outcome_of_final_margin(play_out(position, random_) + handicap_shift_);
    }

    if (options_.mcts_net != nullptr) {
      return judge_by_mcts_net(position);
    }

    const Bitboard legal_moves = position.legal_moves();
    const int empty_squares = std::popcount(legal_moves);
    const Score shift =
        position.side_to_move() == Player::kOne ? handicap_shift_ : -handicap_shift_;
    const minimax::FixedEvaluation score =
        minimax::evaluate_pattern_gain_fixed(position, legal_moves, empty_squares, net_) +
        (shift * kMarginUnitsPerHalfPoint);
    const bool exact = empty_squares <= kExactEmptySquares;
    const double win =
        exact ? win_value(score)
              : win_chance(static_cast<double>(score) / kMarginUnitsPerHalfPoint, empty_squares);
    const bool draw = exact && score == 0;
    if (position.side_to_move() == Player::kOne) {
      return Outcome{.win = win, .margin = score, .draw = draw};
    }
    return Outcome{.win = 1.0 - win, .margin = -std::int64_t{score}, .draw = draw};
  }

  // As PUCT judges: a full board by its result, any other position by the net's value. The net
  // gives no margin, which the win objective does not read.
  [[nodiscard]] Outcome judge_by_mcts_net(const Position& position) const {
    if (position.legal_moves() == 0) {
      const Score margin = final_margin(position);
      return Outcome{.win = win_value(margin), .margin = 0, .draw = margin == 0};
    }
    NetOutput output;
    options_.mcts_net->evaluate(std::span{&position, 1}, std::span{&output, 1});
    const double win = value_win_chance(output.value_logit);
    return Outcome{.win = position.side_to_move() == Player::kOne ? win : 1.0 - win, .margin = 0};
  }

  [[nodiscard]] std::uint32_t select_child(std::uint32_t parent) const noexcept {
    const double log_visits = std::log(static_cast<double>(nodes_[parent].visits));
    // Margins are divided by the range of final margins seen so far, so that the means of a
    // node's children span at most 1, as win rates do. Bringing them into [0, 1] would also add
    // an offset, the same for every child, which does not change the choice.
    const double margin_scale =
        std::max(static_cast<double>(highest_margin_) - static_cast<double>(lowest_margin_), 1.0);

    std::uint32_t best = kNoNode;
    double best_value = 0.0;
    for (std::uint32_t child = nodes_[parent].first_child; child != kNoNode;
         child = nodes_[child].next_sibling) {
      const TreeNode& node = nodes_[child];
      const double value =
          mean(node, margin_scale) +
          options_.exploration * std::sqrt(log_visits / static_cast<double>(node.visits));
      if (best == kNoNode || value > best_value) {
        best = child;
        best_value = value;
      }
    }
    return best;
  }

  [[nodiscard]] double mean(const TreeNode& node, double margin_scale) const noexcept {
    const auto visits = static_cast<double>(node.visits);
    if (options_.objective == Objective::kWin) {
      return node.win_sum / visits;
    }
    return static_cast<double>(node.margin_sum) / visits / margin_scale;
  }

  [[nodiscard]] std::uint32_t expand(std::uint32_t parent, Position& position) {
    const int move_index = random_square(nodes_[parent].untried_moves, random_);
    nodes_[parent].untried_moves &= ~(Bitboard{1} << move_index);

    MoveUndo undo;
    position.make_move_unchecked(move_index, undo);
    const auto child = static_cast<std::uint32_t>(nodes_.size());
    nodes_.push_back(TreeNode{
        .untried_moves = position.legal_moves(),
        .next_sibling = nodes_[parent].first_child,
        .move_index = static_cast<std::uint8_t>(move_index),
    });
    nodes_[parent].first_child = child;
    return child;
  }

  void back_up(std::span<const std::uint32_t> path, const Outcome& outcome) noexcept {
    Player mover = opponent(root_.side_to_move());
    for (const std::uint32_t index : path) {
      TreeNode& node = nodes_[index];
      const bool player_one = mover == Player::kOne;
      ++node.visits;
      node.win_sum += player_one ? outcome.win : 1.0 - outcome.win;
      node.margin_sum += player_one ? outcome.margin : -outcome.margin;
      if (outcome.draw) {
        ++node.draws;
      }
      mover = opponent(mover);
    }
  }

  [[nodiscard]] std::uint32_t most_visited_child(std::uint32_t parent) const noexcept {
    std::uint32_t best = kNoNode;
    for (std::uint32_t child = nodes_[parent].first_child; child != kNoNode;
         child = nodes_[child].next_sibling) {
      if (best == kNoNode || nodes_[child].visits > nodes_[best].visits ||
          (nodes_[child].visits == nodes_[best].visits &&
           nodes_[child].move_index < nodes_[best].move_index)) {
        best = child;
      }
    }
    return best;
  }

  std::vector<TreeNode>& nodes_;
  std::size_t capacity_;
  const SearchOptions& options_;
  const minimax::PatternGainTables& net_;
  const Position& root_;
  Random random_;
  // What player one's final margin gains from a handicap other than the standard one.
  Score handicap_shift_;
  std::uint64_t simulations_ = 0;
  std::uint64_t reused_visits_ = 0;
  std::uint64_t depth_sum_ = 0;
  std::size_t selective_depth_ = 0;
  std::uint32_t best_child_ = kNoNode;
  std::uint64_t prunings_ = 0;
  bool can_make_room_ = true;
  std::int64_t lowest_margin_ = std::numeric_limits<std::int64_t>::max();
  std::int64_t highest_margin_ = std::numeric_limits<std::int64_t>::min();
};

}  // namespace

std::string_view objective_name(Objective objective) noexcept {
  return objective == Objective::kWin ? "win" : "margin";
}

std::string_view value_name(Value value) noexcept {
  return value == Value::kPlayout ? "playout" : "net";
}

std::string_view selection_name(Selection selection) noexcept {
  return selection == Selection::kUcb1 ? "ucb1" : "puct";
}

// Fitted to the outcomes of 1,600 games of minimax with run2/g000 at 100,000 positions a move from
// development-v2 openings, and checked on 400 more (tools/mcts_win_chance.py; docs/research-log.md,
// 2026-12-09). The steepness is quadratic in the number of empty squares, and two offsets are
// linear in it: one for the side to move, which the net overrates early in the game, and one for
// Player 1, which it overrates later.
double win_chance(double score, int empty_squares) noexcept {
  constexpr std::array<double, 3> kSteepness{0.471598, -0.529950, 0.668508};
  constexpr std::array<double, 2> kMoverOffset{0.129661, 0.318512};
  constexpr std::array<double, 2> kPlayerOneOffset{0.235646, -0.474394};
  constexpr double kMiddle = 24.0;

  const double x = (static_cast<double>(empty_squares) - kMiddle) / kMiddle;
  const double steepness = kSteepness[0] + (x * (kSteepness[1] + (x * kSteepness[2])));
  const double mover_offset = kMoverOffset[0] + (x * kMoverOffset[1]);
  const double player_one_offset = kPlayerOneOffset[0] + (x * kPlayerOneOffset[1]);
  // Player 1 moves first on a board of an odd number of squares, so it is to move when an odd
  // number are empty.
  const bool player_one_to_move = empty_squares % 2 == 1;
  const double logit = (score * steepness) - mover_offset -
                       (player_one_to_move ? player_one_offset : -player_one_offset);
  return 1.0 / (1.0 + std::exp(-logit));
}

namespace {

[[nodiscard]] SearchOptions checked(const SearchOptions& options) {
  if (options.mcts_net != nullptr &&
      (options.value != Value::kNet || options.objective != Objective::kWin)) {
    throw std::invalid_argument{"an MCTS net needs the net value and the win objective"};
  }
  if (options.selection == Selection::kPuct && options.mcts_net == nullptr) {
    throw std::invalid_argument{"PUCT needs an MCTS net"};
  }
  return options;
}

}  // namespace

Search::Search(const SearchOptions& options)
    : options_{checked(options)},
      net_{options.net != nullptr ? options.net : minimax::default_net()},
      node_capacity_{std::clamp<std::size_t>(
          options.tree_bytes /
              (options.selection == Selection::kPuct ? sizeof(PuctNode) : sizeof(TreeNode)),
          1, kNoNode)} {
  if (options_.selection == Selection::kPuct) {
    puct_nodes_.reserve(node_capacity_);
  } else {
    nodes_.reserve(node_capacity_);
  }
}

const SearchOptions& Search::options() const noexcept { return options_; }

const minimax::Net& Search::net() const noexcept { return *net_; }

std::size_t Search::node_capacity() const noexcept { return node_capacity_; }

std::size_t Search::tree_storage_bytes() const noexcept {
  return node_capacity_ *
         (options_.selection == Selection::kPuct ? sizeof(PuctNode) : sizeof(TreeNode));
}

SearchResult Search::search(const Position& position, const engine::EngineLimits& limits,
                            int handicap_half_points, const ProgressSink& progress) {
  if (options_.mcts_net != nullptr && handicap_half_points != kPlayerTwoHandicapHalfPoints) {
    throw std::invalid_argument{"an MCTS net searches with the standard handicap only"};
  }
  const Bitboard legal_moves = position.legal_moves();
  if (legal_moves == 0) {
    return {};
  }
  if (!limits.nodes.has_value() && !limits.move_time.has_value()) {
    return SearchResult{.best_move =
                            Move{.square = square_from_index(std::countr_zero(legal_moves))}};
  }

  const Budget budget{limits};
  std::optional<Position> previous_root;
  if (options_.tree_reuse && tree_handicap_half_points_ == handicap_half_points) {
    previous_root = tree_root_;
  }
  tree_root_ = position;
  tree_handicap_half_points_ = handicap_half_points;
  if (options_.selection == Selection::kPuct) {
    return detail::search_puct(puct_nodes_, node_capacity_, options_, position, previous_root,
                               budget, progress);
  }
  TreeSearch tree{nodes_,   node_capacity_,       options_,     net_->pattern_gain(),
                  position, handicap_half_points, previous_root};
  return run_search(tree, budget, progress);
}

void Search::new_game() noexcept { tree_root_.reset(); }

}  // namespace poe2::mcts
