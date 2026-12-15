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

#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

#include "poe2/mcts/net.hpp"
#include "poe2/mcts/options.hpp"
#include "poe2/mcts/search.hpp"
#include "search_internal.hpp"

namespace poe2::mcts::detail {

namespace {

// The first child of a node whose children a thread is adding or sorting: until it is done, other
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
  bool sorted = false;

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
#ifdef __EMSCRIPTEN__
  // Kept out of line in WebAssembly so browser JITs tier up the hot simulation function by call
  // count within a millisecond rather than waiting for on-stack replacement.
  [[gnu::noinline]]
#endif
  bool run_simulation() {
    if (room() < static_cast<std::size_t>(kCellCount) && can_make_room_) {
      make_room();
    }
    std::array<Bitboard, 2> bits{root_.board().bits(Player::kOne),
                                 root_.board().bits(Player::kTwo)};
    int mover = player_index(root_.side_to_move());
    int ply = root_.ply();
    std::array<std::uint32_t, kCellCount + 1> path;
    std::size_t length = 0;
    std::uint32_t node = 0;
    path[length++] = node;

    while (nodes_[node].child_count() != 0) {
      node = select_child(node);
      bits[static_cast<std::size_t>(mover)] |= Bitboard{1} << nodes_[node].move_index();
      mover ^= 1;
      ++ply;
      path[length++] = node;
    }

    const Player side_to_move = mover == 0 ? Player::kOne : Player::kTwo;
    back_up(std::span{path}.first(length),
            judge_and_expand(node, bits[0], bits[1], side_to_move, ply));
    ++simulations_;
    depth_sum_ += length - 1;
    selective_depth_ = std::max(selective_depth_, length - 1);
    return length > 1 && make_best_if_most_visited(path[1]);
  }

  // Expands an unexpanded root once before helper threads start, so they spread across its
  // children immediately instead of contending on root evaluation while one thread expands it.
  void expand_root_for_threads(const Budget& budget) {
    if (nodes_[0].child_count() != 0 || nodes_[0].visits >= budget.visit_limit() ||
        budget.out_of_time()) {
      return;
    }
    const Bitboard p1 = root_.board().bits(Player::kOne);
    const Bitboard p2 = root_.board().bits(Player::kTwo);
    const int ply = root_.ply();
    const std::array<std::uint32_t, 1> path{0};
    if (ply == kCellCount) {
      back_up(path, judge_finished(p1, p2));
      return;
    }
    const auto children = static_cast<std::size_t>(kCellCount - ply);
    const bool expand = children <= room();
    LeafEvaluation eval;
    net_.evaluate_leaf(p1, p2, root_.side_to_move(), ply, handicap_half_points_, expand, eval);
    if (expand) {
      const auto first = static_cast<std::uint32_t>(nodes_.size());
      add_children_sorted(eval, [this](const PuctNode& child) { nodes_.push_back(child); });
      nodes_[0].set_children(first, children);
      nodes_[0].set_children_sorted();
    }
    back_up(path, judge_by_net(eval.value_logit, root_.side_to_move()));
  }

  // One simulation among threads, or false once the root has the visits the budget allows
  // (run_on_threads). A simulation counts its visit at each node on its way down, as UCB1's do,
  // and a node's children are added by the one thread that first reaches it; a thread that
  // reaches it while they are being added judges it as a leaf.
#ifdef __EMSCRIPTEN__
  [[gnu::noinline]]
#endif
  bool simulate_on_threads(Worker& worker, std::uint64_t limit) {
    const std::atomic_ref<std::uint64_t> root_visits{nodes_[0].visits};
    if (root_visits.fetch_add(1, std::memory_order_relaxed) >= limit) {
      root_visits.fetch_sub(1, std::memory_order_relaxed);
      return false;
    }
    std::array<Bitboard, 2> bits{root_.board().bits(Player::kOne),
                                 root_.board().bits(Player::kTwo)};
    int mover = player_index(root_.side_to_move());
    int ply = root_.ply();
    std::array<std::uint32_t, kCellCount + 1> path;
    std::size_t length = 0;
    std::uint32_t node = 0;
    path[length++] = node;

    for (Children children = children_now(node); children.count != 0;
         children = children_now(node)) {
      const std::uint32_t child = select_child_on_threads(node, children);
      if (child == kNoNode) {
        break;
      }
      node = child;
      std::atomic_ref<std::uint64_t>{nodes_[node].visits}.fetch_add(1, std::memory_order_relaxed);
      bits[static_cast<std::size_t>(mover)] |= Bitboard{1} << shared_move_index(node);
      mover ^= 1;
      ++ply;
      path[length++] = node;
    }

    const Player side_to_move = mover == 0 ? Player::kOne : Player::kTwo;
    back_up_on_threads(std::span{path}.first(length),
                       judge_and_expand_on_threads(node, bits[0], bits[1], side_to_move, ply));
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
      result.average_depth_hundredths = depth_sum_ * engine::kHundredthsPerDepth / simulations_;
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
      if (children.count != 0) {
        kept.keep_range(children.first, children.count);
      }
    }
    kept.count();
    std::uint32_t dest = 0;
    for (std::size_t word_index = root / 64; word_index < kept.word_count(); ++word_index) {
      std::uint64_t mask = kept.word(word_index);
      const auto base = static_cast<std::uint32_t>(word_index * 64);
      while (mask != 0) {
        const std::uint32_t index = base + static_cast<std::uint32_t>(std::countr_zero(mask));
        mask &= mask - 1;
        PuctNode node = nodes_[index];
        if (node.child_count() != 0) {
          node.first_child = kept.new_index(node.first_child);
        }
        nodes_[dest++] = node;
      }
    }
    nodes_.shrink(kept.size());
  }

  // Removes the children of the nodes with fewer visits than pruning_threshold() chooses, and the
  // subtrees below them, so that the tree has room again for a position's children. Such a node
  // keeps its own results, and the next simulation that reaches it judges it again and adds its
  // children anew. The root's children stay, and the kept children of a node stay together, in
  // their existing order.
  void make_room() {
    const auto size = static_cast<std::uint32_t>(nodes_.size());
    detail::ChildrenByVisits children_by_visits{};
    for (std::uint32_t parent = 1; parent < size; ++parent) {
      const PuctNode& node = nodes_[parent];
      if (const std::uint32_t count = node.child_count(); count != 0) {
        children_by_visits[static_cast<std::size_t>(std::bit_width(node.visits))] += count;
      }
    }
    const std::uint64_t threshold = detail::pruning_threshold(children_by_visits, size);
    if (threshold == 0) {
      can_make_room_ = false;
      return;
    }

    detail::KeptNodes kept{size};
    kept.keep(0);
    if (const Children root_children = children_of(nodes_[0]); root_children.count != 0) {
      kept.keep_range(root_children.first, root_children.count);
    }
    for (std::uint32_t parent = 1; parent < size; ++parent) {
      const PuctNode& node = nodes_[parent];
      if (node.visits < threshold) {
        continue;
      }
      if (const std::uint32_t count = node.child_count(); count != 0) {
        kept.keep_range(node.first_child, count);
      }
    }
    kept.count();

    // A node moves down only over removed nodes, all before it.
    std::uint32_t dest = 0;
    for (std::size_t word_index = 0; word_index < kept.word_count(); ++word_index) {
      std::uint64_t mask = kept.word(word_index);
      const auto base = static_cast<std::uint32_t>(word_index * 64);
      while (mask != 0) {
        const std::uint32_t index = base + static_cast<std::uint32_t>(std::countr_zero(mask));
        mask &= mask - 1;
        PuctNode node = nodes_[index];
        if (node.child_count() != 0) {
          if (index != 0 && node.visits < threshold) {
            node.forget_children();
          } else {
            node.first_child = kept.new_index(node.first_child);
          }
        }
        nodes_[dest++] = node;
      }
    }
    nodes_.shrink(kept.size());
    if (best_child_ != kNoNode) {
      best_child_ = kept.new_index(best_child_);
    }
    ++prunings_;
  }

  // Only the child a simulation went through gained a visit, so only it can have become the most
  // visited. Among equal visits the lower square index wins.
  [[nodiscard]] bool make_best_if_most_visited(std::uint32_t child) noexcept {
    if (child == best_child_) {
      return false;
    }
    if (best_child_ != kNoNode &&
        (nodes_[child].visits < nodes_[best_child_].visits ||
         (nodes_[child].visits == nodes_[best_child_].visits &&
          nodes_[child].move_index() > nodes_[best_child_].move_index()))) {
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

  // While threads may be adding or sorting children. A node's first child is published last,
  // with release, so a thread that reads it with acquire sees the count and the children whole;
  // the mark that they are sorted is published with release too, after the sorted children.
  [[nodiscard]] Children children_now(std::uint32_t node) const noexcept {
    PuctNode& shared = nodes_[node];
    const std::uint32_t first =
        std::atomic_ref<std::uint32_t>{shared.first_child}.load(std::memory_order_acquire);
    if (first >= kAddingChildren) {
      return {};
    }
    const std::uint64_t packed =
        std::atomic_ref<std::uint64_t>{shared.move_children_draws}.load(std::memory_order_acquire);
    return Children{.first = first,
                    .count = static_cast<std::uint32_t>((packed >> PuctNode::kChildCountShift) &
                                                        PuctNode::kChildCountMask),
                    .sorted = (packed & PuctNode::kChildrenSortedBit) != 0};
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
  [[nodiscard]] Judgement judge_and_expand(std::uint32_t node, Bitboard player_one,
                                           Bitboard player_two, Player side_to_move, int ply) {
    if (ply == kCellCount) {
      return judge_finished(player_one, player_two);
    }

    const auto children = static_cast<std::size_t>(kCellCount - ply);
    const bool expand = children <= room();
    LeafEvaluation eval;
    net_.evaluate_leaf(player_one, player_two, side_to_move, ply, handicap_half_points_, expand,
                       eval);
    if (expand) {
      const auto first = static_cast<std::uint32_t>(nodes_.size());
      nodes_[node].set_children(first, children);
      add_children_unsorted(eval, first,
                            [this](const PuctNode& child) { nodes_.push_back(child); });
    }
    return judge_by_net(eval.value_logit, side_to_move);
  }

  // As judge_and_expand(), among threads: of the threads that reach a node before its children
  // are published, the first adds them, and the others judge it by the net alone.
  [[nodiscard]] Judgement judge_and_expand_on_threads(std::uint32_t node, Bitboard player_one,
                                                      Bitboard player_two, Player side_to_move,
                                                      int ply) {
    if (ply == kCellCount) {
      return judge_finished(player_one, player_two);
    }

    const std::atomic_ref<std::uint32_t> first_child{nodes_[node].first_child};
    std::uint32_t leaf = kNoNode;
    const bool adds =
        first_child.compare_exchange_strong(leaf, kAddingChildren, std::memory_order_relaxed);
    LeafEvaluation eval;
    net_.evaluate_leaf(player_one, player_two, side_to_move, ply, handicap_half_points_, adds,
                       eval);
    if (adds) {
      const auto count = static_cast<std::uint32_t>(eval.move_count);
      const std::uint32_t first = nodes_.claim(count);
      if (first == kNoNode) {
        first_child.store(kNoNode, std::memory_order_relaxed);
        full_.store(true, std::memory_order_relaxed);
      } else {
        std::uint32_t index = first;
        add_children_unsorted(
            eval, first, [this, &index](const PuctNode& child) { nodes_.write(index++, child); });
        std::atomic_ref<std::uint64_t>{nodes_[node].move_children_draws}.fetch_or(
            std::uint64_t{count} << PuctNode::kChildCountShift, std::memory_order_relaxed);
        first_child.store(first, std::memory_order_release);
      }
    }
    return judge_by_net(eval.value_logit, side_to_move);
  }

  [[nodiscard]] Judgement judge_finished(Bitboard player_one, Bitboard player_two) const noexcept {
    const Score margin =
        (2 * (score_of_pieces(player_one) - score_of_pieces(player_two))) - handicap_half_points_;
    return Judgement{.player_one_win = win_value(margin), .draw = margin == 0};
  }

  [[nodiscard]] static Judgement judge_by_net(std::int32_t value_logit,
                                              Player side_to_move) noexcept {
    const double chance = value_win_chance(value_logit);
    return Judgement{.player_one_win = side_to_move == Player::kOne ? chance : 1.0 - chance};
  }

  // Gives `add` a position's children, which go from `first`, without sorting them, and then places
  // the highest-prior child (lowest square on tie) at `first`. The remaining children are sorted
  // lazily on the second selection.
  template <typename Add>
  void add_children_unsorted(const LeafEvaluation& eval, std::uint32_t first, Add&& add) {
    std::uint32_t best_index = first;
    float best_prior = -1.0F;
    for (std::size_t i = 0; i < eval.move_count; ++i) {
      const float prior = eval.priors[i];
      add(PuctNode{.prior = prior,
                   .move_children_draws = static_cast<std::uint64_t>(eval.moves[i])});
      if (prior > best_prior) {
        best_prior = prior;
        best_index = first + static_cast<std::uint32_t>(i);
      }
    }
    if (best_index != first) {
      std::swap(nodes_[first], nodes_[best_index]);
    }
  }

  // Sorts the unvisited tail children[first + 1 .. end) by (prior DESC, move_index ASC).
  void sort_unvisited_tail(std::uint32_t start, std::uint32_t end) noexcept {
    const std::size_t count = end - start;
    if (count <= 1) {
      return;
    }
    std::array<std::uint64_t, kCellCount> keys;
    for (std::size_t i = 0; i < count; ++i) {
      const PuctNode& child = nodes_[start + static_cast<std::uint32_t>(i)];
      const std::uint32_t bits = std::bit_cast<std::uint32_t>(child.prior);
      keys[i] = (static_cast<std::uint64_t>(bits) << 8U) |
                static_cast<std::uint64_t>(kCellCount - 1 - child.move_index());
    }
    std::sort(keys.begin(), keys.begin() + static_cast<std::ptrdiff_t>(count),
              std::greater<std::uint64_t>{});
    for (std::size_t i = 0; i < count; ++i) {
      PuctNode& child = nodes_[start + static_cast<std::uint32_t>(i)];
      child.prior = std::bit_cast<float>(static_cast<std::uint32_t>(keys[i] >> 8U));
      child.move_children_draws =
          static_cast<std::uint64_t>(kCellCount - 1 - static_cast<int>(keys[i] & 0xFFU));
    }
  }

  // Gives `add` a position's children, ordered by descending prior and ascending square index.
  // Because priors are non-negative finite floats, their IEEE-754 bit pattern has the same order.
  template <typename Add>
  static void add_children_sorted(const LeafEvaluation& eval, Add&& add) {
    std::array<std::uint64_t, kCellCount> ordered;
    for (std::size_t i = 0; i < eval.move_count; ++i) {
      const std::uint32_t bits = std::bit_cast<std::uint32_t>(eval.priors[i]);
      ordered[i] = (static_cast<std::uint64_t>(bits) << 8U) |
                   static_cast<std::uint64_t>(kCellCount - 1 - eval.moves[i]);
    }
    std::sort(ordered.begin(), ordered.begin() + static_cast<std::ptrdiff_t>(eval.move_count),
              std::greater<std::uint64_t>{});
    for (std::size_t index = 0; index < eval.move_count; ++index) {
      const auto bits = static_cast<std::uint32_t>(ordered[index] >> 8U);
      const int square = kCellCount - 1 - static_cast<int>(ordered[index] & 0xFFU);
      add(PuctNode{.prior = std::bit_cast<float>(bits),
                   .move_children_draws = static_cast<std::uint64_t>(square)});
    }
  }

  template <bool Atomic>
  [[nodiscard]] std::uint64_t node_visits(const PuctNode& node) const noexcept {
    if constexpr (Atomic) {
      return load(node.visits);
    } else {
      return node.visits;
    }
  }

  template <bool Atomic>
  [[nodiscard]] double node_win_sum(const PuctNode& node) const noexcept {
    if constexpr (Atomic) {
      return load(node.win_sum);
    } else {
      return node.win_sum;
    }
  }

  template <bool Atomic>
  [[nodiscard]] int node_move_index(std::uint32_t index) const noexcept {
    if constexpr (Atomic) {
      return shared_move_index(index);
    } else {
      return nodes_[index].move_index();
    }
  }

  static constexpr double kStrictPriorMargin = 2e-6;

  template <bool Atomic>
  [[nodiscard]] std::uint32_t select_from_children(const Children& children, double exploration,
                                                   double first_play,
                                                   bool can_early_stop) const noexcept {
    std::uint32_t best = children.first;
    int best_move = kCellCount;
    double best_value = -std::numeric_limits<double>::infinity();
    std::uint32_t child = children.first;
    const std::uint32_t end = children.end();

    // NOLINTBEGIN(portability-simd-intrinsics): scalar tail covers other architectures.
#if defined(__AVX2__)
    const __m256d v_expl = _mm256_set1_pd(exploration);
    const __m256d v_ones = _mm256_set1_pd(1.0);
    __m256d v_best = _mm256_set1_pd(best_value);
    for (; child + 4 <= end; child += 4) {
      const PuctNode& c0 = nodes_[child];
      const PuctNode& c1 = nodes_[child + 1];
      const PuctNode& c2 = nodes_[child + 2];
      const PuctNode& c3 = nodes_[child + 3];
      const std::uint64_t v0 = node_visits<Atomic>(c0);
      const std::uint64_t v1 = node_visits<Atomic>(c1);
      const std::uint64_t v2 = node_visits<Atomic>(c2);
      const std::uint64_t v3 = node_visits<Atomic>(c3);
      if ((v0 == 0) | (v1 == 0) | (v2 == 0) | (v3 == 0)) {
        break;
      }
      const __m256d v_visits = _mm256_set_pd(static_cast<double>(static_cast<std::int64_t>(v3)),
                                             static_cast<double>(static_cast<std::int64_t>(v2)),
                                             static_cast<double>(static_cast<std::int64_t>(v1)),
                                             static_cast<double>(static_cast<std::int64_t>(v0)));
      const __m256d v_win = _mm256_set_pd(node_win_sum<Atomic>(c3), node_win_sum<Atomic>(c2),
                                          node_win_sum<Atomic>(c1), node_win_sum<Atomic>(c0));
      const __m256d v_prior =
          _mm256_set_pd(static_cast<double>(c3.prior), static_cast<double>(c2.prior),
                        static_cast<double>(c1.prior), static_cast<double>(c0.prior));
      const __m256d v_mean = _mm256_div_pd(v_win, v_visits);
      const __m256d v_term =
          _mm256_div_pd(_mm256_mul_pd(v_expl, v_prior), _mm256_add_pd(v_ones, v_visits));
      const __m256d v_val = _mm256_add_pd(v_mean, v_term);
      const int mask = _mm256_movemask_pd(_mm256_cmp_pd(v_val, v_best, _CMP_GE_OQ));
      if (mask != 0) {
        alignas(32) std::array<double, 4> vals{};
        _mm256_store_pd(vals.data(), v_val);
        for (int lane = 0; lane < 4; ++lane) {
          if ((mask & (1 << lane)) != 0) {
            const double val = vals[static_cast<std::size_t>(lane)];
            const std::uint32_t idx = child + static_cast<std::uint32_t>(lane);
            const int move = node_move_index<Atomic>(idx);
            if (val > best_value || (val == best_value && move < best_move)) {
              best = idx;
              best_value = val;
              best_move = move;
            }
          }
        }
        v_best = _mm256_set1_pd(best_value);
      }
    }
    if (child + 2 <= end) {
      const PuctNode& c0 = nodes_[child];
      const PuctNode& c1 = nodes_[child + 1];
      const std::uint64_t v0 = node_visits<Atomic>(c0);
      const std::uint64_t v1 = node_visits<Atomic>(c1);
      if ((v0 != 0) & (v1 != 0)) {
        const __m128d v_visits = _mm_set_pd(static_cast<double>(static_cast<std::int64_t>(v1)),
                                            static_cast<double>(static_cast<std::int64_t>(v0)));
        const __m128d v_win = _mm_set_pd(node_win_sum<Atomic>(c1), node_win_sum<Atomic>(c0));
        const __m128d v_prior =
            _mm_set_pd(static_cast<double>(c1.prior), static_cast<double>(c0.prior));
        const __m128d v_mean = _mm_div_pd(v_win, v_visits);
        const __m128d v_term = _mm_div_pd(_mm_mul_pd(_mm_set1_pd(exploration), v_prior),
                                          _mm_add_pd(_mm_set1_pd(1.0), v_visits));
        const __m128d v_val = _mm_add_pd(v_mean, v_term);
        const int mask = _mm_movemask_pd(_mm_cmpge_pd(v_val, _mm_set1_pd(best_value)));
        if (mask != 0) {
          alignas(16) std::array<double, 2> vals{};
          _mm_store_pd(vals.data(), v_val);
          for (int lane = 0; lane < 2; ++lane) {
            if ((mask & (1 << lane)) != 0) {
              const double val = vals[static_cast<std::size_t>(lane)];
              const std::uint32_t idx = child + static_cast<std::uint32_t>(lane);
              const int move = node_move_index<Atomic>(idx);
              if (val > best_value || (val == best_value && move < best_move)) {
                best = idx;
                best_value = val;
                best_move = move;
              }
            }
          }
        }
        child += 2;
      }
    }
#elif defined(__wasm_simd128__)
    const v128_t v_expl = wasm_f64x2_splat(exploration);
    const v128_t v_ones = wasm_f64x2_splat(1.0);
    v128_t v_best = wasm_f64x2_splat(best_value);
    for (; child + 2 <= end; child += 2) {
      const PuctNode& c0 = nodes_[child];
      const PuctNode& c1 = nodes_[child + 1];
      const std::uint64_t v0 = node_visits<Atomic>(c0);
      const std::uint64_t v1 = node_visits<Atomic>(c1);
      if ((v0 == 0) || (v1 == 0)) {
        break;
      }
      const v128_t v_visits = wasm_f64x2_make(static_cast<double>(static_cast<std::int64_t>(v0)),
                                              static_cast<double>(static_cast<std::int64_t>(v1)));
      const v128_t v_win = wasm_f64x2_make(node_win_sum<Atomic>(c0), node_win_sum<Atomic>(c1));
      const v128_t v_prior =
          wasm_f64x2_make(static_cast<double>(c0.prior), static_cast<double>(c1.prior));
      const v128_t v_mean = wasm_f64x2_div(v_win, v_visits);
      const v128_t v_term =
          wasm_f64x2_div(wasm_f64x2_mul(v_expl, v_prior), wasm_f64x2_add(v_ones, v_visits));
      const v128_t v_val = wasm_f64x2_add(v_mean, v_term);
      const int mask = wasm_i64x2_bitmask(wasm_f64x2_ge(v_val, v_best));
      if (mask != 0) {
        if ((mask & 1) != 0) {
          const double val = wasm_f64x2_extract_lane(v_val, 0);
          const int move = node_move_index<Atomic>(child);
          if (val > best_value || (val == best_value && move < best_move)) {
            best = child;
            best_value = val;
            best_move = move;
          }
        }
        if ((mask & 2) != 0) {
          const double val = wasm_f64x2_extract_lane(v_val, 1);
          const int move = node_move_index<Atomic>(child + 1);
          if (val > best_value || (val == best_value && move < best_move)) {
            best = child + 1;
            best_value = val;
            best_move = move;
          }
        }
        v_best = wasm_f64x2_splat(best_value);
      }
    }
#elif defined(__SSE2__)
    const __m128d v_expl = _mm_set1_pd(exploration);
    const __m128d v_ones = _mm_set1_pd(1.0);
    __m128d v_best = _mm_set1_pd(best_value);
    for (; child + 2 <= end; child += 2) {
      const PuctNode& c0 = nodes_[child];
      const PuctNode& c1 = nodes_[child + 1];
      const std::uint64_t v0 = node_visits<Atomic>(c0);
      const std::uint64_t v1 = node_visits<Atomic>(c1);
      if ((v0 == 0) || (v1 == 0)) {
        break;
      }
      const __m128d v_visits = _mm_set_pd(static_cast<double>(static_cast<std::int64_t>(v1)),
                                          static_cast<double>(static_cast<std::int64_t>(v0)));
      const __m128d v_win = _mm_set_pd(node_win_sum<Atomic>(c1), node_win_sum<Atomic>(c0));
      const __m128d v_prior =
          _mm_set_pd(static_cast<double>(c1.prior), static_cast<double>(c0.prior));
      const __m128d v_mean = _mm_div_pd(v_win, v_visits);
      const __m128d v_term = _mm_div_pd(_mm_mul_pd(v_expl, v_prior), _mm_add_pd(v_ones, v_visits));
      const __m128d v_val = _mm_add_pd(v_mean, v_term);
      const int mask = _mm_movemask_pd(_mm_cmpge_pd(v_val, v_best));
      if (mask != 0) {
        alignas(16) std::array<double, 2> vals{};
        _mm_store_pd(vals.data(), v_val);
        for (int lane = 0; lane < 2; ++lane) {
          if ((mask & (1 << lane)) != 0) {
            const double val = vals[static_cast<std::size_t>(lane)];
            const std::uint32_t idx = child + static_cast<std::uint32_t>(lane);
            const int move = node_move_index<Atomic>(idx);
            if (val > best_value || (val == best_value && move < best_move)) {
              best = idx;
              best_value = val;
              best_move = move;
            }
          }
        }
        v_best = _mm_set1_pd(best_value);
      }
    }
#endif
    // NOLINTEND(portability-simd-intrinsics)

    for (; child < end; ++child) {
      const PuctNode& candidate = nodes_[child];
      const std::uint64_t candidate_visits = node_visits<Atomic>(candidate);
      if (candidate_visits == 0) {
        const auto prior = static_cast<double>(candidate.prior);
        const double value = first_play + (exploration * prior);
        const int move = node_move_index<Atomic>(child);
        if (value > best_value || (value == best_value && move < best_move)) {
          best = child;
          best_value = value;
          best_move = move;
        }
        if (can_early_stop && options_.puct * prior > kStrictPriorMargin) [[likely]] {
          break;
        }
        continue;
      }
      const auto visits = static_cast<double>(static_cast<std::int64_t>(candidate_visits));
      const double mean = node_win_sum<Atomic>(candidate) / visits;
      const double value = mean + (exploration * candidate.prior / (1.0 + visits));
      if (value > best_value ||
          (value == best_value && node_move_index<Atomic>(child) < best_move)) {
        best = child;
        best_value = value;
        best_move = node_move_index<Atomic>(child);
      }
    }
    return best;
  }

  // A node with children has been visited at least once: by the simulation that added them.
  // On the first selection after expansion, all children are unvisited and children.first holds
  // the highest-prior child; when `puct * prior > kStrictPriorMargin`, it is returned in O(1).
  // On the second selection, the remaining unvisited children are sorted once in (prior DESC,
  // square ASC) order, after which selection stops at the first unvisited child satisfying the
  // same margin.
  [[nodiscard]] std::uint32_t select_child(std::uint32_t parent) noexcept {
    PuctNode& node = nodes_[parent];
    const Children children = children_of(node);
    if (!node.children_sorted()) {
      const PuctNode& first_child = nodes_[children.first];
      if (options_.puct * static_cast<double>(first_child.prior) > kStrictPriorMargin) [[likely]] {
        if (first_child.visits == 0) {
          return children.first;
        }
        sort_unvisited_tail(children.first + 1, children.end());
        node.set_children_sorted();
      }
    }

    const auto parent_visits = static_cast<double>(static_cast<std::int64_t>(node.visits));
    const double exploration = options_.puct * std::sqrt(parent_visits);
    const double first_play = 1.0 - (node.win_sum / parent_visits) - options_.first_play_reduction;
    return select_from_children<false>(children, exploration, first_play, node.children_sorted());
  }

  // As select_child(), with the visits that simulations in flight counted on their way down: each
  // counts as a loss until its result comes back. kNoNode while another thread sorts the children,
  // when the caller judges the node as a leaf. A child's prior never changes once its place is
  // final: the first child's from the start, the others' once they are sorted.
  [[nodiscard]] std::uint32_t select_child_on_threads(std::uint32_t parent, Children children) {
    if (!children.sorted) {
      const PuctNode& first_child = nodes_[children.first];
      if (options_.puct * static_cast<double>(first_child.prior) > kStrictPriorMargin) [[likely]] {
        if (load(first_child.visits) == 0) {
          return children.first;
        }
        if (!sort_children_on_threads(parent, children)) {
          return kNoNode;
        }
        children.sorted = true;
      }
    }

    const PuctNode& node = nodes_[parent];
    const auto parent_visits = static_cast<double>(static_cast<std::int64_t>(load(node.visits)));
    const double exploration = options_.puct * std::sqrt(parent_visits);
    const double first_play =
        1.0 - (load(node.win_sum) / parent_visits) - options_.first_play_reduction;
    return select_from_children<true>(children, exploration, first_play, children.sorted);
  }

  // Sorts a node's children after the first, as select_child() does, unless another thread has,
  // and returns true, or false while another thread sorts them. The first child of a node that is
  // sorted passes the margin, so no thread selects or reads the others while they are unsorted,
  // and they are all unvisited; while the node is marked as having its children added, no thread
  // reaches them.
  bool sort_children_on_threads(std::uint32_t parent, const Children& children) noexcept {
    const std::atomic_ref<std::uint32_t> first_child{nodes_[parent].first_child};
    std::uint32_t first = children.first;
    if (!first_child.compare_exchange_strong(first, kAddingChildren, std::memory_order_acquire,
                                             std::memory_order_relaxed)) {
      return false;
    }
    const std::atomic_ref<std::uint64_t> packed{nodes_[parent].move_children_draws};
    if ((packed.load(std::memory_order_relaxed) & PuctNode::kChildrenSortedBit) == 0) {
      sort_unvisited_tail(children.first + 1, children.end());
      packed.fetch_or(PuctNode::kChildrenSortedBit, std::memory_order_release);
    }
    first_child.store(children.first, std::memory_order_release);
    return true;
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

  // Among equal visits the lower square index wins.
  [[nodiscard]] std::uint32_t most_visited_child(std::uint32_t parent) const noexcept {
    const Children children = children_now(parent);
    std::uint32_t best = kNoNode;
    std::uint64_t best_visits = 0;
    int best_move = kCellCount;
    for (std::uint32_t child = children.first; child < children.end(); ++child) {
      const std::uint64_t visits = load(nodes_[child].visits);
      if (visits > best_visits ||
          (visits == best_visits && visits > 0 && shared_move_index(child) < best_move)) {
        best = child;
        best_visits = visits;
        best_move = shared_move_index(child);
      }
    }
    return best;
  }

  // Children are ordered by descending prior and ascending square index.
  [[nodiscard]] std::uint32_t highest_prior_child(const Children& children) const noexcept {
    return children.first;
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

[[gnu::noinline]] SearchResult search_puct(PuctNodes& nodes, const SearchOptions& options,
                                           const Position& root, int handicap_half_points,
                                           const std::optional<Position>& previous_root,
                                           const Budget& budget, const ProgressSink& progress) {
  PuctSearch tree{nodes, options, root, handicap_half_points, previous_root};
  if (options.threads > 1) {
    tree.expand_root_for_threads(budget);
    return run_on_threads(tree, budget, progress, options.threads, options.seed ^ root.hash());
  }
  return run_search(tree, budget, progress);
}

}  // namespace poe2::mcts::detail
