#include "poe2/mcts/search.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "poe2/mcts/net.hpp"
#include "poe2/minimax/evaluation.hpp"
#include "search_internal.hpp"

namespace poe2::mcts {

static_assert(kMarginUnitsPerHalfPoint == minimax::kPatternGainScale);

namespace {

using detail::Budget;
using detail::Clock;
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

// Plays uniformly random moves to the end of the game and returns player one's final margin. The
// side to move places the stones of the even plies, so only who holds each square is tracked, and
// the full board is scored once at the end. The generator is kept in a local while the moves are
// drawn: the square indices are bytes, which may alias anything, so the compiler would otherwise
// store and reload the generator at every move.
[[nodiscard]] Score play_out(const Position& position, Random& random) noexcept {
  std::array<std::uint8_t, kCellCount> squares{};
  std::uint32_t count = 0;
  for (Bitboard empty = position.legal_moves(); empty != 0; empty &= empty - 1) {
    squares[count] = static_cast<std::uint8_t>(std::countr_zero(empty));
    ++count;
  }

  Random local_random = random;
  Bitboard movers = position.board().bits(position.side_to_move());
  for (std::uint32_t played = 0; played < count; ++played) {
    std::swap(squares[played], squares[played + local_random.below(count - played)]);
    movers |= Bitboard{(played & 1U) ^ 1U} << squares[played];
  }
  random = local_random;

  const Bitboard player_one =
      position.side_to_move() == Player::kOne ? movers : kBoardMask & ~movers;
  return 2 * (score_of_pieces(player_one) - score_of_pieces(kBoardMask & ~player_one)) -
         kPlayerTwoHandicapHalfPoints;
}

// A field that threads may be writing. Relaxed: a reader needs each value whole, and no order
// among them; a node's place in the tree is published separately, with release and acquire. The
// field is never a const object, only read through a const method, and std::atomic_ref takes no
// const type before C++26.
template <typename Field>
[[nodiscard]] Field load(const Field& field) noexcept {
  return std::atomic_ref<Field>{const_cast<Field&>(field)}.load(std::memory_order_relaxed);
}

// The golden ratio's fraction in 64 bits (SplitMix64's increment), to give each thread's random
// numbers a different seed.
inline constexpr std::uint64_t kThreadSeedStep = 0x9e3779b97f4a7c15ULL;

// With threads, the calling thread looks for a new most visited move this often in its own
// simulations, for its reports.
inline constexpr std::uint64_t kSimulationsPerBestMoveCheck = 8;

class TreeSearch final {
 public:
  // Continues the tree of the previous root if it holds the root, and otherwise starts a new one.
  TreeSearch(TreeNodes& nodes, std::size_t capacity, const SearchOptions& options,
             const minimax::PatternGainTables& net, const Position& root, int handicap_half_points,
             const std::optional<Position>& previous_root)
      : nodes_{nodes},
        capacity_{capacity},
        options_{options},
        net_{net},
        root_{root},
        random_{options.seed ^ root.hash()},
        handicap_half_points_{handicap_half_points},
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

  [[nodiscard]] std::uint64_t depth_sum() const noexcept { return depth_sum_; }

  // Runs simulations on `threads` threads, the calling thread and helpers, until the budget is
  // spent or its depth is reached, which the calling thread looks at every few of its own
  // simulations, and returns the result. The threads share the tree without locks (docs/mcts.md,
  // Threads): a simulation counts its visit at each node on its way down, before its result,
  // which makes the threads' simulations in flight look like losses and spreads them over the
  // tree. They claim a node's untried moves and add children with compare-and-swap, and the
  // calling thread pauses the helpers between their simulations to prune a full tree. It reports
  // as one thread does, looking for a new most visited move every few of its own simulations.
  [[nodiscard]] SearchResult run_on_threads(const detail::Budget& budget,
                                            const ProgressSink& progress, int threads) {
    const std::uint64_t limit = budget.visit_limit();
    std::vector<std::unique_ptr<Worker>> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (int index = 0; index < threads; ++index) {
      workers.push_back(std::make_unique<Worker>(
          options_.seed ^ root_.hash() ^ (static_cast<std::uint64_t>(index) * kThreadSeedStep)));
    }
    std::vector<std::jthread> helpers;
    helpers.reserve(workers.size() - 1);
    for (std::size_t index = 1; index < workers.size(); ++index) {
      running_.fetch_add(1, std::memory_order_acq_rel);
      try {
        helpers.emplace_back([this, &worker = *workers[index], limit] { help(worker, limit); });
      } catch (const std::system_error&) {
        // A search with fewer threads than asked for is still a search.
        running_.fetch_sub(1, std::memory_order_acq_rel);
        break;
      }
    }

    // Destroyed before the helpers are joined, so that they stop, and are not left parked, also
    // when a report or a pruning throws.
    const Release release{*this};
    Worker& own = *workers.front();
    Clock::time_point last_report = Clock::now();
    bool report_reused = reused_visits_ > 0;
    for (std::uint64_t simulations = 0;; ++simulations) {
      if (full_.load(std::memory_order_relaxed) && can_make_room_) {
        make_room_on_threads();
      }
      if (simulations % detail::kSimulationsPerClockCheck == 0 &&
          (budget.past_deadline() || deep_enough_on_threads(budget, workers))) {
        break;
      }
      if (!simulate_on_threads(own, limit)) {
        break;
      }
      if (!progress) {
        continue;
      }
      const bool best_move_changed =
          (simulations + 1) % kSimulationsPerBestMoveCheck == 0 && make_best_most_visited();
      if (best_move_changed || report_reused ||
          ((simulations + 1) % detail::kSimulationsPerClockCheck == 0 &&
           Clock::now() - last_report >= kProgressInterval)) {
        report_reused = false;
        count_threads_work(workers);
        progress(result());
        last_report = Clock::now();
      }
    }
    stop_.store(true, std::memory_order_relaxed);
    helpers.clear();
    count_threads_work(workers);
    best_child_ = most_visited_child(0);
    return result();
  }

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
      position.make_move_unchecked(nodes_[node].move_index(), undo);
      path[length++] = node;
    }
    if (nodes_[node].untried_moves != 0 && nodes_.size() < capacity_) {
      node = expand(node, position);
      path[length++] = node;
    }

    const Outcome outcome = judge(position, random_);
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
                        .tree_nodes = nodes_.size_now(),
                        .prunings = prunings_};
    if (simulations_ > 0) {
      result.lowest_margin = half_points(load(lowest_margin_));
      result.highest_margin = half_points(load(highest_margin_));
      result.average_depth = static_cast<double>(depth_sum_) / static_cast<double>(simulations_);
      result.selective_depth = static_cast<int>(selective_depth_);
    }

    // Threads may be searching, so the tree is read as simulate_on_threads() reads it.
    for (std::uint32_t child = first_child(0); child != kNoNode;
         child = nodes_[child].next_sibling) {
      TreeNode& node = nodes_[child];
      const std::uint64_t node_visits = load(node.visits);
      const auto visits = static_cast<double>(node_visits);
      result.root_moves.push_back(RootMove{
          .move = Move{.square = square_from_index(shared_move_index(child))},
          .visits = node_visits,
          .win_rate = load(node.win_sum) / visits,
          .draw_rate = static_cast<double>(load(node.move_and_draws) >> 8U) / visits,
          .mean_margin = half_points(load(node.margin_sum)) / visits,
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
  // What one thread keeps of its own while threads share the tree. The calling thread reads its
  // counts for reports while the thread writes them.
  struct alignas(64) Worker {
    explicit Worker(std::uint64_t seed) noexcept : random{seed} {}

    Random random;
    std::atomic<std::uint64_t> depth_sum{0};
    std::atomic<std::uint64_t> selective_depth{0};
  };

  struct Release {
    explicit Release(TreeSearch& owner) noexcept : search{owner} {}
    Release(const Release&) = delete;
    Release& operator=(const Release&) = delete;
    ~Release() {
      search.stop_.store(true, std::memory_order_relaxed);
      search.pause_.store(false, std::memory_order_release);
      search.pause_.notify_all();
    }

    TreeSearch& search;
  };

  // A helper's loop: simulations until the visit limit or the calling thread's stop, parking
  // between two of them while the calling thread prunes the tree.
  void help(Worker& worker, std::uint64_t limit) {
    while (!stop_.load(std::memory_order_relaxed)) {
      if (pause_.load(std::memory_order_acquire)) {
        parked_.fetch_add(1, std::memory_order_acq_rel);
        pause_.wait(true, std::memory_order_acquire);
        parked_.fetch_sub(1, std::memory_order_acq_rel);
        continue;
      }
      if (!simulate_on_threads(worker, limit)) {
        break;
      }
    }
    running_.fetch_sub(1, std::memory_order_acq_rel);
  }

  // Prunes the tree once every running helper has parked between two simulations.
  void make_room_on_threads() {
    pause_.store(true, std::memory_order_seq_cst);
    while (parked_.load(std::memory_order_acquire) < running_.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    full_.store(false, std::memory_order_relaxed);
    make_room();
    pause_.store(false, std::memory_order_release);
    pause_.notify_all();
  }

  // One simulation among threads, or false once the root has the visits the budget allows.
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
    while (true) {
      Bitboard untried = load(nodes_[node].untried_moves);
      if (untried != 0) {
        const Expansion expansion = expand_on_threads(node, untried, position, worker.random);
        if (expansion.child != kNoNode) {
          path[length++] = expansion.child;
          break;
        }
        if (expansion.no_room) {
          break;
        }
      }
      // Every move of the node has been taken, perhaps by other threads, so choose among the
      // children added so far.
      const std::uint32_t first =
          std::atomic_ref<std::uint32_t>{nodes_[node].first_child}.load(std::memory_order_acquire);
      if (first == kNoNode) {
        break;
      }
      node = select_child_on_threads(node, first);
      std::atomic_ref<std::uint64_t>{nodes_[node].visits}.fetch_add(1, std::memory_order_relaxed);
      position.make_move_unchecked(shared_move_index(node), undo);
      path[length++] = node;
    }

    const Outcome outcome = judge(position, worker.random);
    note_margin_on_threads(outcome.margin);
    back_up_on_threads(std::span{path}.first(length), outcome);
    worker.depth_sum.store(worker.depth_sum.load(std::memory_order_relaxed) + (length - 1),
                           std::memory_order_relaxed);
    if (length - 1 > worker.selective_depth.load(std::memory_order_relaxed)) {
      worker.selective_depth.store(length - 1, std::memory_order_relaxed);
    }
    return true;
  }

  struct Expansion {
    std::uint32_t child = kNoNode;
    bool no_room = false;
  };

  // Claims one of the node's untried moves, adds its child, with the simulation's visit, and
  // makes the move in the position. No child when other threads took every move first, or when
  // the tree is full, which gives the move back and asks the calling thread to prune.
  Expansion expand_on_threads(std::uint32_t parent, Bitboard untried, Position& position,
                              Random& random) {
    const std::atomic_ref<Bitboard> moves{nodes_[parent].untried_moves};
    while (untried != 0) {
      const int move_index = random_square(untried, random);
      const Bitboard move = Bitboard{1} << move_index;
      if (!moves.compare_exchange_weak(untried, untried & ~move, std::memory_order_relaxed)) {
        continue;
      }
      const std::uint32_t child = nodes_.claim();
      if (child == kNoNode) {
        moves.fetch_or(move, std::memory_order_relaxed);
        full_.store(true, std::memory_order_relaxed);
        return Expansion{.no_room = true};
      }
      MoveUndo undo;
      position.make_move_unchecked(move_index, undo);
      nodes_.write(child, TreeNode{
                              .untried_moves = position.legal_moves(),
                              .visits = 1,
                              .move_and_draws = static_cast<std::uint64_t>(move_index),
                          });
      // Publishes the child with release, so that a thread that finds it through the parent with
      // acquire sees it whole, and its later siblings too.
      const std::atomic_ref<std::uint32_t> first{nodes_[parent].first_child};
      std::uint32_t next = first.load(std::memory_order_acquire);
      do {
        nodes_[child].next_sibling = next;
      } while (!first.compare_exchange_weak(next, child, std::memory_order_release,
                                            std::memory_order_acquire));
      return Expansion{.child = child};
    }
    return {};
  }

  [[nodiscard]] std::uint32_t select_child_on_threads(std::uint32_t parent,
                                                      std::uint32_t first) const noexcept {
    const double log_visits = std::log(static_cast<double>(load(nodes_[parent].visits)));
    const double margin_scale = std::max(
        static_cast<double>(load(highest_margin_)) - static_cast<double>(load(lowest_margin_)),
        1.0);
    std::uint32_t best = kNoNode;
    double best_value = 0.0;
    // A published node's next sibling never changes while threads search.
    for (std::uint32_t child = first; child != kNoNode; child = nodes_[child].next_sibling) {
      TreeNode& node = nodes_[child];
      const auto visits = static_cast<double>(load(node.visits));
      const double mean = options_.objective == Objective::kWin
                              ? load(node.win_sum) / visits
                              : static_cast<double>(load(node.margin_sum)) / visits / margin_scale;
      const double value = mean + (options_.exploration * std::sqrt(log_visits / visits));
      if (best == kNoNode || value > best_value) {
        best = child;
        best_value = value;
      }
    }
    return best;
  }

  [[nodiscard]] int shared_move_index(std::uint32_t node) const noexcept {
    return static_cast<int>(load(nodes_[node].move_and_draws) & 0xFFU);
  }

  // The visits were counted on the way down.
  void back_up_on_threads(std::span<const std::uint32_t> path, const Outcome& outcome) noexcept {
    Player mover = opponent(root_.side_to_move());
    for (const std::uint32_t index : path) {
      TreeNode& node = nodes_[index];
      const bool player_one = mover == Player::kOne;
      std::atomic_ref<double>{node.win_sum}.fetch_add(player_one ? outcome.win : 1.0 - outcome.win,
                                                      std::memory_order_relaxed);
      std::atomic_ref<std::int64_t>{node.margin_sum}.fetch_add(
          player_one ? outcome.margin : -outcome.margin, std::memory_order_relaxed);
      if (outcome.draw) {
        std::atomic_ref<std::uint64_t>{node.move_and_draws}.fetch_add(TreeNode::kOneDraw,
                                                                      std::memory_order_relaxed);
      }
      mover = opponent(mover);
    }
  }

  void note_margin_on_threads(std::int64_t margin) noexcept {
    const std::atomic_ref<std::int64_t> lowest{lowest_margin_};
    std::int64_t low = lowest.load(std::memory_order_relaxed);
    while (margin < low && !lowest.compare_exchange_weak(low, margin, std::memory_order_relaxed)) {
      // low now holds the lowest margin another thread stored.
    }
    const std::atomic_ref<std::int64_t> highest{highest_margin_};
    std::int64_t high = highest.load(std::memory_order_relaxed);
    while (margin > high &&
           !highest.compare_exchange_weak(high, margin, std::memory_order_relaxed)) {
      // high now holds the highest margin another thread stored.
    }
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

  [[nodiscard]] bool deep_enough_on_threads(const detail::Budget& budget,
                                            const std::vector<std::unique_ptr<Worker>>& workers) {
    if (!budget.limits_depth()) {
      return false;
    }
    count_threads_work(workers);
    return budget.deep_enough(depth_sum_, simulations_);
  }

  // Gathers what the threads have done so far into the counts the result reads.
  void count_threads_work(const std::vector<std::unique_ptr<Worker>>& workers) {
    simulations_ = load(nodes_[0].visits) - reused_visits_;
    depth_sum_ = 0;
    for (const std::unique_ptr<Worker>& worker : workers) {
      depth_sum_ += worker->depth_sum.load(std::memory_order_relaxed);
      selective_depth_ = std::max<std::size_t>(
          selective_depth_, worker->selective_depth.load(std::memory_order_relaxed));
    }
  }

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
      const Bitboard stone = Bitboard{1} << nodes_[child].move_index();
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
    nodes_.shrink(kept.size());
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
          node.untried_moves |= Bitboard{1} << nodes_[child].move_index();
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
    nodes_.shrink(kept.size());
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
           (first.visits == second.visits && first.move_index() < second.move_index());
  }

  [[nodiscard]] std::vector<Move> principal_variation(std::uint32_t child) const {
    std::vector<Move> line;
    for (std::uint32_t node = child; node != kNoNode; node = most_visited_child(node)) {
      line.push_back(Move{.square = square_from_index(shared_move_index(node))});
    }
    return line;
  }

  [[nodiscard]] std::uint32_t first_child(std::uint32_t node) const noexcept {
    return std::atomic_ref<std::uint32_t>{nodes_[node].first_child}.load(std::memory_order_acquire);
  }

  [[nodiscard]] static double half_points(std::int64_t margin) noexcept {
    return static_cast<double>(margin) / kMarginUnitsPerHalfPoint;
  }

  [[nodiscard]] Outcome judge(const Position& position, Random& random) const {
    if (options_.value == Value::kPlayout) {
      return outcome_of_final_margin(play_out(position, random) + handicap_shift_);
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
      const Score margin = final_margin(position, handicap_half_points_);
      return Outcome{.win = win_value(margin), .margin = 0, .draw = margin == 0};
    }
    NetOutput output;
    options_.mcts_net->evaluate(std::span{&position, 1}, std::span{&output, 1},
                                handicap_half_points_);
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
        .move_and_draws = static_cast<std::uint64_t>(move_index),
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
        node.move_and_draws += TreeNode::kOneDraw;
      }
      mover = opponent(mover);
    }
  }

  // Read as simulate_on_threads() reads the tree, since threads may be searching.
  [[nodiscard]] std::uint32_t most_visited_child(std::uint32_t parent) const noexcept {
    std::uint32_t best = kNoNode;
    std::uint64_t best_visits = 0;
    for (std::uint32_t child = first_child(parent); child != kNoNode;
         child = nodes_[child].next_sibling) {
      const std::uint64_t visits = load(nodes_[child].visits);
      if (best == kNoNode || visits > best_visits ||
          (visits == best_visits && shared_move_index(child) < shared_move_index(best))) {
        best = child;
        best_visits = visits;
      }
    }
    return best;
  }

  TreeNodes& nodes_;
  std::size_t capacity_;
  const SearchOptions& options_;
  const minimax::PatternGainTables& net_;
  const Position& root_;
  Random random_;
  int handicap_half_points_;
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
  // With threads: whether a thread found the tree full, the calling thread's stop and pause, and
  // the helpers still simulating and those parked for a pruning.
  std::atomic<bool> full_{false};
  std::atomic<bool> stop_{false};
  std::atomic<bool> pause_{false};
  std::atomic<int> running_{0};
  std::atomic<int> parked_{0};
};

}  // namespace

TreeNodes::TreeNodes(std::size_t capacity)
    : nodes_{std::allocator<TreeNode>{}.allocate(capacity)}, capacity_{capacity} {}

TreeNodes::~TreeNodes() { std::allocator<TreeNode>{}.deallocate(nodes_, capacity_); }

void TreeNodes::push_back(const TreeNode& node) noexcept {
  std::construct_at(&nodes_[size_], node);
  ++size_;
}

void TreeNodes::write(std::uint32_t index, const TreeNode& node) noexcept {
  std::construct_at(&nodes_[index], node);
}

std::uint32_t TreeNodes::claim() noexcept {
  const std::atomic_ref<std::size_t> size{size_};
  std::size_t index = size.load(std::memory_order_relaxed);
  do {
    if (index >= capacity_) {
      return kNoNode;
    }
  } while (!size.compare_exchange_weak(index, index + 1, std::memory_order_relaxed));
  return static_cast<std::uint32_t>(index);
}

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
  if (options.threads < 1 || options.threads > kMaximumThreads) {
    throw std::invalid_argument{"threads must be from 1 through " +
                                std::to_string(kMaximumThreads)};
  }
  if (options.threads > 1 && options.selection == Selection::kPuct) {
    throw std::invalid_argument{"PUCT searches on one thread"};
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
          1, kNoNode)},
      nodes_{options.selection == Selection::kPuct ? 0 : node_capacity_} {
  if (options_.selection == Selection::kPuct) {
    puct_nodes_.reserve(node_capacity_);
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
  if (options_.mcts_net != nullptr &&
      std::abs(handicap_half_points) > kLargestNetHandicapHalfPoints) {
    throw std::invalid_argument{"an MCTS net searches with a handicap of at most " +
                                std::to_string(kLargestNetHandicapHalfPoints) +
                                " half-points either way"};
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
    return detail::search_puct(puct_nodes_, node_capacity_, options_, position,
                               handicap_half_points, previous_root, budget, progress);
  }
  TreeSearch tree{nodes_,   node_capacity_,       options_,     net_->pattern_gain(),
                  position, handicap_half_points, previous_root};
  if (options_.threads > 1) {
    return tree.run_on_threads(budget, progress, options_.threads);
  }
  return run_search(tree, budget, progress);
}

void Search::new_game() noexcept { tree_root_.reset(); }

}  // namespace poe2::mcts
