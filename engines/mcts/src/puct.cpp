#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

#include "poe2/mcts/net.hpp"
#include "poe2/mcts/options.hpp"
#include "poe2/mcts/search.hpp"
#include "search_internal.hpp"

namespace poe2::mcts::detail {

namespace {

// The first child of a node whose children a thread is adding: until they are published, other
// threads judge the node as a leaf.
inline constexpr std::uint32_t kAddingChildren = kNoNode - 1;

static_assert(kMaximumTreeMegabytes * kMebibyte / sizeof(PuctNode) < kAddingChildren);

// What a simulation found at the position it reached.
struct Judgement {
  // Player one's chance of winning.
  double player_one_win = 0.0;
  // A finished game with a final margin of 0 after the handicap.
  bool draw = false;
};

// A node's children, which lie next to each other from `first`.
struct Children {
  std::uint32_t first = kNoNode;
  std::uint32_t count = 0;

  [[nodiscard]] std::uint32_t end() const noexcept { return first + count; }
};

class PuctSearch final {
 public:
  // Continues the tree of the previous root if it holds the root, and otherwise starts a new one.
  PuctSearch(PuctNodes& nodes, const SearchOptions& options, const Position& root,
             int handicap_half_points, const std::optional<Position>& previous_root)
      : nodes_{nodes},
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
    if (room() < static_cast<std::size_t>(kCellCount) && can_make_room_) {
      make_room();
    }
    Position position = root_;
    std::array<std::uint32_t, kCellCount + 1> path{};
    std::size_t length = 0;
    std::uint32_t node = 0;
    path[length++] = node;

    MoveUndo undo;
    while (nodes_[node].child_count() != 0) {
      node = select_child(node);
      position.make_move_unchecked(nodes_[node].move_index(), undo);
      path[length++] = node;
    }

    back_up(std::span{path}.first(length), judge_and_expand(node, position));
    ++simulations_;
    depth_sum_ += length - 1;
    selective_depth_ = std::max(selective_depth_, length - 1);
    return length > 1 && make_best_if_most_visited(path[1]);
  }

  // One simulation among threads, or false once the root has the visits the budget allows
  // (run_on_threads). A simulation counts its visit at each node on its way down, as UCB1's do,
  // and a node's children are added by the one thread that first reaches it; a thread that
  // reaches it while they are being added judges it as a leaf.
  bool simulate_on_threads(Worker& worker, std::uint64_t limit) {
    const std::atomic_ref<std::uint64_t> root_visits{nodes_[0].visits};
    if (root_visits.fetch_add(1, std::memory_order_relaxed) >= limit) {
      root_visits.fetch_sub(1, std::memory_order_relaxed);
      return false;
    }
    Position position = root_;
    std::array<std::uint32_t, kCellCount + 1> path{};
    std::size_t length = 0;
    std::uint32_t node = 0;
    path[length++] = node;

    MoveUndo undo;
    for (Children children = children_now(node); children.count != 0;
         children = children_now(node)) {
      node = select_child_on_threads(node, children);
      std::atomic_ref<std::uint64_t>{nodes_[node].visits}.fetch_add(1, std::memory_order_relaxed);
      position.make_move_unchecked(shared_move_index(node), undo);
      path[length++] = node;
    }

    back_up_on_threads(std::span{path}.first(length), judge_and_expand_on_threads(node, position));
    worker.count(length - 1);
    return true;
  }

  // Whether the calling thread should prune the tree before its next simulation: when a thread
  // found no room for a position's children, or when the room left might not hold one's, the
  // point at which one thread prunes.
  [[nodiscard]] bool needs_room() noexcept {
    return can_make_room_ &&
           (full_.load(std::memory_order_relaxed) ||
            capacity() - nodes_.size_now() < static_cast<std::size_t>(kCellCount));
  }

  // Prunes the tree while no other thread searches.
  void make_room_on_threads() {
    full_.store(false, std::memory_order_relaxed);
    make_room();
  }

  // Whether another move is the most visited at the root since the last look.
  [[nodiscard]] bool make_best_most_visited() {
    const std::uint32_t best = most_visited_child(0);
    if (best == best_child_) {
      return false;
    }
    best_child_ = best;
    return true;
  }

  // Gathers what the threads have done so far into the counts the result reads.
  void count_threads_work(const Workers& workers) {
    simulations_ = load(nodes_[0].visits) - reused_visits_;
    depth_sum_ = 0;
    for (const std::unique_ptr<Worker>& worker : workers) {
      depth_sum_ += worker->depth_sum.load(std::memory_order_relaxed);
      selective_depth_ = std::max<std::size_t>(
          selective_depth_, worker->selective_depth.load(std::memory_order_relaxed));
    }
  }

  // After the threads have stopped.
  void finish_on_threads() { best_child_ = most_visited_child(0); }

  // Threads may be searching, so the tree is read as simulate_on_threads() reads it.
  [[nodiscard]] SearchResult result() const {
    SearchResult result{.simulations = simulations_,
                        .reused_visits = reused_visits_,
                        .tree_nodes = nodes_.size_now(),
                        .prunings = prunings_};
    if (simulations_ > 0) {
      result.average_depth = static_cast<double>(depth_sum_) / static_cast<double>(simulations_);
      result.selective_depth = static_cast<int>(selective_depth_);
    }
    const Children children = children_now(0);
    for (std::uint32_t child = children.first; child < children.end(); ++child) {
      const PuctNode& node = nodes_[child];
      const std::uint64_t node_visits = load(node.visits);
      if (node_visits == 0) {
        continue;
      }
      const auto visits = static_cast<double>(node_visits);
      result.root_moves.push_back(RootMove{
          .move = move_of(child),
          .visits = node_visits,
          .win_rate = load(node.win_sum) / visits,
          .draw_rate =
              static_cast<double>(load(node.move_children_draws) >> PuctNode::kDrawShift) / visits,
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
    } else if (children.count != 0) {
      result.best_move = move_of(highest_prior_child(children));
    } else {
      result.best_move = Move{.square = square_from_index(std::countr_zero(root_.legal_moves()))};
    }
    return result;
  }

 private:
  [[nodiscard]] std::size_t capacity() const noexcept { return nodes_.capacity(); }

  [[nodiscard]] std::size_t room() const noexcept { return capacity() - nodes_.size(); }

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
    const Children children = children_of(nodes_[node]);
    for (std::uint32_t child = children.first; child < children.end(); ++child) {
      const Bitboard stone = Bitboard{1} << nodes_[child].move_index();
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
      if (!kept.kept(index)) {
        continue;
      }
      const Children children = children_of(nodes_[index]);
      for (std::uint32_t child = children.first; child < children.end(); ++child) {
        kept.keep(child);
      }
    }
    kept.count();
    for (std::uint32_t index = root; index < size; ++index) {
      if (!kept.kept(index)) {
        continue;
      }
      PuctNode node = nodes_[index];
      if (node.child_count() != 0) {
        node.first_child = kept.new_index(node.first_child);
      }
      nodes_[kept.new_index(index)] = node;
    }
    nodes_.shrink(kept.size());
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
          nodes_[parent].child_count();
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
      const Children children = children_of(node);
      for (std::uint32_t child = children.first; child < children.end(); ++child) {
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
      if (node.child_count() != 0) {
        if (index != 0 && node.visits < threshold) {
          node.forget_children();
        } else {
          node.first_child = kept.new_index(node.first_child);
        }
      }
      nodes_[kept.new_index(index)] = node;
    }
    nodes_.shrink(kept.size());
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
      line.push_back(move_of(node));
    }
    return line;
  }

  // While no other thread searches.
  [[nodiscard]] static Children children_of(const PuctNode& node) noexcept {
    return Children{.first = node.first_child, .count = node.child_count()};
  }

  // While threads may be adding children. A node's first child is published last, with release,
  // so a thread that reads it with acquire sees the count and the children whole.
  [[nodiscard]] Children children_now(std::uint32_t node) const noexcept {
    PuctNode& shared = nodes_[node];
    const std::uint32_t first =
        std::atomic_ref<std::uint32_t>{shared.first_child}.load(std::memory_order_acquire);
    if (first >= kAddingChildren) {
      return {};
    }
    return Children{.first = first,
                    .count = static_cast<std::uint32_t>(
                        (load(shared.move_children_draws) >> PuctNode::kChildCountShift) & 0xFFU)};
  }

  [[nodiscard]] Move move_of(std::uint32_t node) const noexcept {
    return Move{.square = square_from_index(shared_move_index(node))};
  }

  [[nodiscard]] int shared_move_index(std::uint32_t node) const noexcept {
    return static_cast<int>(load(nodes_[node].move_children_draws) & 0xFFU);
  }

  // A finished game by its result, any other position by the net's value. The first time a
  // position is reached, its children are added with the net's priors, if the tree has room for
  // all of them; a position whose children did not fit is judged again by the net each time.
  [[nodiscard]] Judgement judge_and_expand(std::uint32_t node, const Position& position) {
    const Bitboard legal_moves = position.legal_moves();
    if (legal_moves == 0) {
      return judge_finished(position);
    }

    NetOutput output;
    net_.evaluate(std::span{&position, 1}, std::span{&output, 1}, handicap_half_points_);
    const auto children = static_cast<std::size_t>(std::popcount(legal_moves));
    if (children <= room()) {
      nodes_[node].set_children(static_cast<std::uint32_t>(nodes_.size()), children);
      add_children(output, legal_moves, [this](const PuctNode& child) { nodes_.push_back(child); });
    }
    return judge_by_net(output, position);
  }

  // As judge_and_expand(), among threads: of the threads that reach a node before its children
  // are published, the first adds them, and the others judge it by the net alone.
  [[nodiscard]] Judgement judge_and_expand_on_threads(std::uint32_t node,
                                                      const Position& position) {
    const Bitboard legal_moves = position.legal_moves();
    if (legal_moves == 0) {
      return judge_finished(position);
    }

    const std::atomic_ref<std::uint32_t> first_child{nodes_[node].first_child};
    std::uint32_t leaf = kNoNode;
    const bool adds =
        first_child.compare_exchange_strong(leaf, kAddingChildren, std::memory_order_relaxed);
    NetOutput output;
    net_.evaluate(std::span{&position, 1}, std::span{&output, 1}, handicap_half_points_);
    if (adds) {
      const auto count = static_cast<std::uint32_t>(std::popcount(legal_moves));
      const std::uint32_t first = nodes_.claim(count);
      if (first == kNoNode) {
        first_child.store(kNoNode, std::memory_order_relaxed);
        full_.store(true, std::memory_order_relaxed);
      } else {
        std::uint32_t index = first;
        add_children(output, legal_moves,
                     [this, &index](const PuctNode& child) { nodes_.write(index++, child); });
        std::atomic_ref<std::uint64_t>{nodes_[node].move_children_draws}.fetch_or(
            std::uint64_t{count} << PuctNode::kChildCountShift, std::memory_order_relaxed);
        first_child.store(first, std::memory_order_release);
      }
    }
    return judge_by_net(output, position);
  }

  [[nodiscard]] Judgement judge_finished(const Position& position) const noexcept {
    const Score margin = final_margin(position, handicap_half_points_);
    return Judgement{.player_one_win = win_value(margin), .draw = margin == 0};
  }

  [[nodiscard]] static Judgement judge_by_net(const NetOutput& output,
                                              const Position& position) noexcept {
    const double chance = value_win_chance(output.value_logit);
    return Judgement{.player_one_win =
                         position.side_to_move() == Player::kOne ? chance : 1.0 - chance};
  }

  // Gives `add` a position's children, in square order, with the net's priors.
  template <typename Add>
  static void add_children(const NetOutput& output, Bitboard legal_moves, Add&& add) {
    const std::array<float, kCellCount> priors = policy_priors(output, legal_moves);
    for (Bitboard squares = legal_moves; squares != 0; squares &= squares - 1) {
      const int square = std::countr_zero(squares);
      add(PuctNode{.prior = priors[static_cast<std::size_t>(square)],
                   .move_children_draws = static_cast<std::uint64_t>(square)});
    }
  }

  // A node with children has been visited at least once: by the simulation that added them.
  [[nodiscard]] std::uint32_t select_child(std::uint32_t parent) const noexcept {
    const PuctNode& node = nodes_[parent];
    const auto parent_visits = static_cast<double>(node.visits);
    const double exploration = options_.puct * std::sqrt(parent_visits);
    const double first_play = 1.0 - (node.win_sum / parent_visits) - options_.first_play_reduction;

    const Children children = children_of(node);
    std::uint32_t best = children.first;
    double best_value = -std::numeric_limits<double>::infinity();
    for (std::uint32_t child = children.first; child < children.end(); ++child) {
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

  // As select_child(), with the visits that simulations in flight counted on their way down: each
  // counts as a loss until its result comes back. A child's prior never changes once published.
  [[nodiscard]] std::uint32_t select_child_on_threads(std::uint32_t parent,
                                                      const Children& children) const noexcept {
    const PuctNode& node = nodes_[parent];
    const auto parent_visits = static_cast<double>(load(node.visits));
    const double exploration = options_.puct * std::sqrt(parent_visits);
    const double first_play =
        1.0 - (load(node.win_sum) / parent_visits) - options_.first_play_reduction;

    std::uint32_t best = children.first;
    double best_value = -std::numeric_limits<double>::infinity();
    for (std::uint32_t child = children.first; child < children.end(); ++child) {
      const PuctNode& candidate = nodes_[child];
      const std::uint64_t candidate_visits = load(candidate.visits);
      const auto visits = static_cast<double>(candidate_visits);
      const double mean = candidate_visits == 0 ? first_play : load(candidate.win_sum) / visits;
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
        node.move_children_draws += PuctNode::kOneDraw;
      }
      mover = opponent(mover);
    }
  }

  // The visits were counted on the way down.
  void back_up_on_threads(std::span<const std::uint32_t> path,
                          const Judgement& judgement) noexcept {
    Player mover = opponent(root_.side_to_move());
    for (const std::uint32_t index : path) {
      PuctNode& node = nodes_[index];
      std::atomic_ref<double>{node.win_sum}.fetch_add(
          mover == Player::kOne ? judgement.player_one_win : 1.0 - judgement.player_one_win,
          std::memory_order_relaxed);
      if (judgement.draw) {
        std::atomic_ref<std::uint64_t>{node.move_children_draws}.fetch_add(
            PuctNode::kOneDraw, std::memory_order_relaxed);
      }
      mover = opponent(mover);
    }
  }

  // Children lie in square order, so the first of equal visits has the lower square index.
  [[nodiscard]] std::uint32_t most_visited_child(std::uint32_t parent) const noexcept {
    const Children children = children_now(parent);
    std::uint32_t best = kNoNode;
    std::uint64_t best_visits = 0;
    for (std::uint32_t child = children.first; child < children.end(); ++child) {
      const std::uint64_t visits = load(nodes_[child].visits);
      if (visits > best_visits) {
        best = child;
        best_visits = visits;
      }
    }
    return best;
  }

  [[nodiscard]] std::uint32_t highest_prior_child(const Children& children) const noexcept {
    std::uint32_t best = children.first;
    for (std::uint32_t child = children.first; child < children.end(); ++child) {
      if (nodes_[child].prior > nodes_[best].prior) {
        best = child;
      }
    }
    return best;
  }

  PuctNodes& nodes_;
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
  std::atomic<bool> full_{false};
};

}  // namespace

SearchResult search_puct(PuctNodes& nodes, const SearchOptions& options, const Position& root,
                         int handicap_half_points, const std::optional<Position>& previous_root,
                         const Budget& budget, const ProgressSink& progress) {
  PuctSearch tree{nodes, options, root, handicap_half_points, previous_root};
  if (options.threads > 1) {
    return run_on_threads(tree, budget, progress, options.threads, options.seed ^ root.hash());
  }
  return run_search(tree, budget, progress);
}

}  // namespace poe2::mcts::detail
