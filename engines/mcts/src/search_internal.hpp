#ifndef POE2_MCTS_SEARCH_INTERNAL_HPP
#define POE2_MCTS_SEARCH_INTERNAL_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <system_error>
#include <thread>
#include <vector>

#include "poe2/engine.hpp"
#include "poe2/mcts/search.hpp"

namespace poe2::mcts::detail {

using Clock = std::chrono::steady_clock;

inline constexpr std::uint64_t kSimulationsPerClockCheck = 64;

// SplitMix64 (Steele, Lea, and Flood, 2014). The standard library's distributions differ between
// implementations, so with them one seed would not give the same moves under GCC, Clang, and
// Emscripten.
class Random final {
 public:
  explicit Random(std::uint64_t seed) noexcept : state_{seed} {}

  [[nodiscard]] std::uint64_t next() noexcept {
    state_ += 0x9e3779b97f4a7c15ULL;
    std::uint64_t mixed = state_;
    mixed = (mixed ^ (mixed >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    mixed = (mixed ^ (mixed >> 27U)) * 0x94d049bb133111ebULL;
    return mixed ^ (mixed >> 31U);
  }

  // A uniform integer from 0 through bound - 1, for bound > 0, by Lemire's multiply-and-reject
  // method ("Fast Random Integer Generation in an Interval", 2019).
  [[nodiscard]] std::uint32_t below(std::uint32_t bound) noexcept {
    std::uint64_t product = (next() >> 32U) * bound;
    auto low = static_cast<std::uint32_t>(product);
    if (low < bound) {
      const std::uint32_t threshold = (0U - bound) % bound;
      while (low < threshold) {
        product = (next() >> 32U) * bound;
        low = static_cast<std::uint32_t>(product);
      }
    }
    return static_cast<std::uint32_t>(product >> 32U);
  }

 private:
  std::uint64_t state_;
};

class Budget final {
 public:
  explicit Budget(const engine::EngineLimits& limits) noexcept
      : simulations_{limits.nodes}, stop_{limits.stop} {
    if (limits.move_time.has_value()) {
      deadline_ = engine::deadline_after(Clock::now(), *limits.move_time);
    }
    if (limits.depth.has_value()) {
      depth_ = static_cast<std::uint64_t>(std::max(*limits.depth, 0));
    }
  }

  [[nodiscard]] bool exhausted(std::uint64_t simulations) const noexcept {
    if (simulations_.has_value() && simulations >= *simulations_) {
      return true;
    }
    return simulations % kSimulationsPerClockCheck == 0 && out_of_time();
  }

  // The most visits the root may have, or the most there can be without a simulation limit.
  [[nodiscard]] std::uint64_t visit_limit() const noexcept {
    return simulations_.value_or(std::numeric_limits<std::uint64_t>::max());
  }

  // Whether the time has run out or the search was stopped, which ends it the same way.
  [[nodiscard]] bool out_of_time() const noexcept {
    return stop_.requested() || (deadline_.has_value() && Clock::now() >= *deadline_);
  }

  [[nodiscard]] bool limits_depth() const noexcept { return depth_.has_value(); }

  // Whether the search's own simulations have reached the depth limit on average: whether the
  // depth a report gives, their average depth rounded down, is at least the limit, as Lc0's
  // `go depth` stops.
  [[nodiscard]] bool deep_enough(std::uint64_t depth_sum,
                                 std::uint64_t simulations) const noexcept {
    return depth_.has_value() && simulations > 0 && depth_sum / simulations >= *depth_;
  }

 private:
  std::optional<std::uint64_t> simulations_;
  engine::StopSignal stop_;
  std::optional<Clock::time_point> deadline_;
  std::optional<std::uint64_t> depth_;
};

#ifdef __EMSCRIPTEN__
// One simulation, which the search loops below call through a volatile function pointer in
// WebAssembly. Binaryen inlines a function with one caller whatever its attributes, and inlined
// into Analyzer::analyze the search made one function of over 200 KB, which browsers optimize
// only after much of a search: on a new engine Node ran half as many simulations. A small
// function called many times is optimized within milliseconds.
template <typename Tree>
[[gnu::noinline]] bool run_one_simulation_indirect(Tree& tree) {
  return tree.run_simulation();
}
#endif

// Runs the tree's simulations until the budget, which counts the root's visits, is spent or its
// depth is reached, reporting to the sink as ProgressSink describes, and returns the tree's
// result. A reused tree already has a best move, so it is reported after the first simulation,
// the first with depths to report. A simulation returns whether it made another move the most
// visited.
template <typename Tree>
[[nodiscard]] SearchResult run_search(Tree& tree, const Budget& budget,
                                      const ProgressSink& progress) {
#ifdef __EMSCRIPTEN__
  bool (*volatile step)(Tree&) = &run_one_simulation_indirect<Tree>;
#endif
  Clock::time_point last_report = Clock::now();
  bool report_reused = tree.reused_visits() > 0;
  while (!budget.exhausted(tree.reused_visits() + tree.simulations()) &&
         !budget.deep_enough(tree.depth_sum(), tree.simulations())) {
#ifdef __EMSCRIPTEN__
    const bool best_move_changed = step(tree);
#else
    const bool best_move_changed = tree.run_simulation();
#endif
    if (!progress) {
      continue;
    }
    if (best_move_changed || report_reused ||
        (tree.simulations() % kSimulationsPerClockCheck == 0 &&
         Clock::now() - last_report >= kProgressInterval)) {
      report_reused = false;
      progress(tree.result());
      last_report = Clock::now();
    }
  }
  return tree.result();
}

// A field that threads may be writing. Relaxed: a reader needs each value whole, and no order
// among them; a node's place in the tree is published separately, with release and acquire. The
// field is never a const object, only read through a const method, and std::atomic_ref takes no
// const type before C++26.
//
// In WebAssembly a plain load, volatile so that the compiler makes it one load as written: every
// atomic access there is sequentially consistent, and WebKit before its change of 2026-10-20
// (bug 327931) compiled an atomic load as a locked addition of zero, a write that took the node's
// cache line from every other thread, so four threads ran fewer simulations than one
// (docs/research-log.md, 2026-12-14). WebAssembly, unlike C++, defines a plain load that races
// with a write: it returns what some writes stored, an aligned word whole on a 64-bit host. A word
// torn on a 32-bit host would misjudge one selection or report, or fail one exchange, which is
// then retried with the word read atomically; a move's bits never change once its node is
// published.
template <typename Field>
[[nodiscard]] Field load(const Field& field) noexcept {
#ifdef __EMSCRIPTEN__
  return *static_cast<const volatile Field*>(&field);
#else
  return std::atomic_ref<Field>{const_cast<Field&>(field)}.load(std::memory_order_relaxed);
#endif
}

// The golden ratio's fraction in 64 bits (SplitMix64's increment), to give each thread's random
// numbers a different seed.
inline constexpr std::uint64_t kThreadSeedStep = 0x9e3779b97f4a7c15ULL;

// With threads, the calling thread looks for a new most visited move this often in its own
// simulations, for its reports.
inline constexpr std::uint64_t kSimulationsPerBestMoveCheck = 8;

// What one thread keeps of its own while threads share a tree. The calling thread reads its
// counts for reports while the thread writes them.
struct alignas(64) Worker {
  explicit Worker(std::uint64_t seed) noexcept : random{seed} {}

  // Counts a simulation that left the tree `depth` moves from the root.
  void count(std::size_t depth) noexcept {
    depth_sum.store(depth_sum.load(std::memory_order_relaxed) + depth, std::memory_order_relaxed);
    if (depth > selective_depth.load(std::memory_order_relaxed)) {
      selective_depth.store(depth, std::memory_order_relaxed);
    }
  }

  Random random;
  std::atomic<std::uint64_t> depth_sum{0};
  std::atomic<std::uint64_t> selective_depth{0};
};

using Workers = std::vector<std::unique_ptr<Worker>>;

// Runs a tree's simulations on several threads, the calling thread and helpers, which share the
// tree without locks (docs/mcts.md, Threads): a simulation counts its visit at each node on its
// way down, before its result, which makes the threads' simulations in flight look like losses
// and spreads them over the tree. The calling thread pauses the helpers between their simulations
// when the tree needs pruning, and reports as one thread does, looking for a new most visited
// move every few of its own simulations.
//
// The tree gives simulate_on_threads(worker, visit limit), one simulation, or false once the root
// has the visits the limit allows; needs_room(), asked by the calling thread before each of its
// simulations, and make_room_on_threads(), called while no other thread searches;
// make_best_most_visited(), whether another move is the most visited since the last look;
// count_threads_work(workers), which gathers the workers' counts for simulations(), depth_sum(),
// and result(); finish_on_threads(), once the helpers have stopped; and reused_visits().
template <typename Tree>
class OnThreads final {
 public:
  explicit OnThreads(Tree& tree) noexcept : tree_{tree} {}

  // Runs until the budget is spent or its depth is reached, which the calling thread looks at
  // every few of its own simulations, and returns the result. Thread i draws its random numbers
  // from seed ^ (i * kThreadSeedStep).
  [[nodiscard]] SearchResult run(const Budget& budget, const ProgressSink& progress, int threads,
                                 std::uint64_t seed) {
    const std::uint64_t limit = budget.visit_limit();
    Workers workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (int index = 0; index < threads; ++index) {
      workers.push_back(
          std::make_unique<Worker>(seed ^ (static_cast<std::uint64_t>(index) * kThreadSeedStep)));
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
#ifdef __EMSCRIPTEN__
    bool (*volatile step)(Tree&, Worker&, std::uint64_t) = &simulate_step;
#endif
    Clock::time_point last_report = Clock::now();
    bool report_reused = tree_.reused_visits() > 0;
    for (std::uint64_t simulations = 0;; ++simulations) {
      if (tree_.needs_room()) {
        make_room();
      }
      if (simulations % kSimulationsPerClockCheck == 0 &&
          (budget.out_of_time() || deep_enough(budget, workers))) {
        break;
      }
#ifdef __EMSCRIPTEN__
      if (!step(tree_, own, limit)) {
        break;
      }
#else
      if (!tree_.simulate_on_threads(own, limit)) {
        break;
      }
#endif
      if (!progress) {
        continue;
      }
      const bool best_move_changed =
          (simulations + 1) % kSimulationsPerBestMoveCheck == 0 && tree_.make_best_most_visited();
      if (best_move_changed || report_reused ||
          ((simulations + 1) % kSimulationsPerClockCheck == 0 &&
           Clock::now() - last_report >= kProgressInterval)) {
        report_reused = false;
        tree_.count_threads_work(workers);
        progress(tree_.result());
        last_report = Clock::now();
      }
    }
    stop_.store(true, std::memory_order_relaxed);
    helpers.clear();
    tree_.count_threads_work(workers);
    tree_.finish_on_threads();
    return tree_.result();
  }

 private:
#ifdef __EMSCRIPTEN__
  [[gnu::noinline]] static bool simulate_step(Tree& tree, Worker& worker, std::uint64_t limit) {
    return tree.simulate_on_threads(worker, limit);
  }
#endif

  struct Release {
    explicit Release(OnThreads& owner) noexcept : threads{owner} {}
    Release(const Release&) = delete;
    Release& operator=(const Release&) = delete;
    ~Release() {
      threads.stop_.store(true, std::memory_order_relaxed);
      threads.pause_.store(false, std::memory_order_release);
      threads.pause_.notify_all();
    }

    OnThreads& threads;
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
      if (!tree_.simulate_on_threads(worker, limit)) {
        break;
      }
    }
    running_.fetch_sub(1, std::memory_order_acq_rel);
  }

  // Prunes the tree once every running helper has parked between two simulations.
  void make_room() {
    pause_.store(true, std::memory_order_seq_cst);
    while (parked_.load(std::memory_order_acquire) < running_.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    tree_.make_room_on_threads();
    pause_.store(false, std::memory_order_release);
    pause_.notify_all();
  }

  [[nodiscard]] bool deep_enough(const Budget& budget, const Workers& workers) {
    if (!budget.limits_depth()) {
      return false;
    }
    tree_.count_threads_work(workers);
    return budget.deep_enough(tree_.depth_sum(), tree_.simulations());
  }

  Tree& tree_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> pause_{false};
  std::atomic<int> running_{0};
  std::atomic<int> parked_{0};
};

template <typename Tree>
[[nodiscard]] SearchResult run_on_threads(Tree& tree, const Budget& budget,
                                          const ProgressSink& progress, int threads,
                                          std::uint64_t seed) {
  return OnThreads<Tree>{tree}.run(budget, progress, threads, seed);
}

// Player one's final margin in half-points: twice the difference in points, less Player 2's
// handicap.
[[nodiscard]] inline Score final_margin(
    const Position& position, int handicap_half_points = kStandardHandicapHalfPoints) noexcept {
  const ScoreByPlayer scores = position.scores();
  return 2 * (scores.player_one - scores.player_two) - handicap_half_points;
}

[[nodiscard]] inline double win_value(std::int64_t margin) noexcept {
  if (margin > 0) {
    return 1.0;
  }
  return margin == 0 ? 0.5 : 0.0;
}

[[nodiscard]] inline std::size_t stone_index(Player player) noexcept {
  return static_cast<std::size_t>(player_index(player));
}

// The stones a later position adds to an earlier one, by player, if it follows it by alternate
// moves from the earlier position's side to move.
[[nodiscard]] inline std::optional<std::array<Bitboard, 2>> stones_added(
    const Position& earlier, const Position& later) noexcept {
  std::array<Bitboard, 2> added{};
  for (const Player player : {Player::kOne, Player::kTwo}) {
    const Bitboard before = earlier.board().bits(player);
    const Bitboard after = later.board().bits(player);
    if ((before & ~after) != 0) {
      return std::nullopt;
    }
    added[stone_index(player)] = after & ~before;
  }
  const int mover = std::popcount(added[stone_index(earlier.side_to_move())]);
  const int other = std::popcount(added[stone_index(opponent(earlier.side_to_move()))]);
  if (mover != other && mover != other + 1) {
    return std::nullopt;
  }
  return added;
}

// The children of a tree's nodes other than the root, counted by the bit width of their parent's
// visits: a pruning at a threshold of 2^k removes the children counted at widths up to k, those of
// the nodes with fewer than 2^k visits.
using ChildrenByVisits = std::array<std::uint64_t, 65>;

// The threshold for pruning a full tree of `nodes` nodes: the smallest power of two that removes at
// least half of them, or if none does, the one that removes every node below the root's children.
// 0 when that removes nothing. A node has at least as many visits as any node below it, so a
// pruning removes whole subtrees.
[[nodiscard]] inline std::uint64_t pruning_threshold(const ChildrenByVisits& children,
                                                     std::size_t nodes) noexcept {
  std::uint64_t removed = 0;
  std::size_t widest = 0;
  for (std::size_t width = 1; width < children.size() - 1; ++width) {
    removed += children[width];
    if (children[width] != 0) {
      widest = width;
    }
    if (removed * 2 >= nodes) {
      return std::uint64_t{1} << width;
    }
  }
  return removed == 0 ? 0 : std::uint64_t{1} << widest;
}

// The nodes a pruning keeps, and where each goes: the kept nodes keep their order and move down
// over the removed ones, so a node's new index is the number of kept nodes before it, and a child
// still lies after its parent. It takes 12 bytes for every 64 nodes.
class KeptNodes final {
 public:
  explicit KeptNodes(std::size_t nodes) : words_((nodes + 63) / 64), counts_(words_.size()) {}

  void keep(std::uint32_t node) noexcept { words_[node / 64] |= bit(node); }

  // Marks [first, first + count) as kept; requires 0 < count <= 64.
  void keep_range(std::uint32_t first, std::uint32_t count) noexcept {
    const std::size_t word_index = first / 64;
    const unsigned offset = first % 64;
    const std::uint64_t mask =
        count == 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << count) - std::uint64_t{1};
    words_[word_index] |= mask << offset;
    if (offset + count > 64) {
      words_[word_index + 1] |= mask >> (64 - offset);
    }
  }

  // Counts the kept nodes, after the last keep() and before the first new_index().
  void count() noexcept {
    std::uint32_t total = 0;
    for (std::size_t word = 0; word < words_.size(); ++word) {
      counts_[word] = total;
      total += static_cast<std::uint32_t>(std::popcount(words_[word]));
    }
    size_ = total;
  }

  [[nodiscard]] bool kept(std::uint32_t node) const noexcept {
    return (words_[node / 64] & bit(node)) != 0;
  }

  [[nodiscard]] std::size_t word_count() const noexcept { return words_.size(); }
  [[nodiscard]] std::uint64_t word(std::size_t index) const noexcept { return words_[index]; }

  [[nodiscard]] std::uint32_t new_index(std::uint32_t node) const noexcept {
    return counts_[node / 64] +
           static_cast<std::uint32_t>(std::popcount(words_[node / 64] & (bit(node) - 1)));
  }

  [[nodiscard]] std::size_t size() const noexcept { return size_; }

 private:
  [[nodiscard]] static std::uint64_t bit(std::uint32_t node) noexcept {
    return std::uint64_t{1} << (node % 64);
  }

  std::vector<std::uint64_t> words_;
  std::vector<std::uint32_t> counts_;
  std::size_t size_ = 0;
};

// Memory of `bytes` for a tree or a graph, aligned for 64-byte nodes and, on Linux, in pages of
// 2 MiB (search.cpp).
[[nodiscard]] void* allocate_tree_memory(std::size_t bytes);
void free_tree_memory(void* memory, std::size_t bytes) noexcept;

// A node of PUCT's graph, in three parts, which a search reads at different times: its results,
// which a selection reads of every child it reaches by more than one edge; its shape, which a
// selection reads of the node it chooses at; and its record, which finding a position, linking it,
// and pruning read. One node is one cache line: nodes in blocks of four, with each part beside the
// same parts of the other three, ran 2 to 10% fewer simulations a second, whether the results and
// the shape shared their lines or not (docs/research-log.md, 2026-12-16). A node's results are from
// the point of view of the player who made the move into it, as a TreeNode's are.
struct PuctNodeStats {
  // The sum of the simulations' chances of a win, scaled by PuctEdge::kWinScale, a draw counting
  // half, over the node's own evaluations and its edges' shares: each edge's visits * kWinScale
  // less its win sum.
  std::int64_t win_sum = 0;
  // The simulations through the node (with threads, those in flight included).
  std::uint64_t visits = 0;
};

struct PuctNodeShape {
  static constexpr std::uint8_t kSortedBit = 1U << 0U;
  static constexpr std::uint8_t kDirty0Bit = 1U << 1U;
  static constexpr std::uint8_t kDirty1Bit = 1U << 2U;
  static constexpr std::uint8_t kCompactBit = 1U << 3U;

  // The simulations that ended in a known draw: a finished game whose final margin after the
  // handicap is 0.
  std::uint32_t draws = 0;
  // The position's first stored edge, or kNoNode before expansion.
  std::uint32_t first_edge = kNoNode;
  // On one thread, the second edge linked to this node when it has two parents, so a backup
  // through one marks the other dirty without the other polling on every selection.
  std::uint32_t second_parent = kNoNode;
  // The stones on the board (read-only after creation).
  std::uint8_t ply_value = 0;
  // On one thread a compact list has its highest-prior moves in sorted order.
  std::uint8_t flags = 0;
  // The edges that lead to a node.
  std::uint8_t children = 0;
  // On one thread, the length of the contiguous prefix of visited edges from first_edge.
  std::uint8_t visited_prefix = 0;

  [[nodiscard]] int ply() const noexcept { return static_cast<int>(ply_value); }
  [[nodiscard]] std::uint32_t edge_count() const noexcept {
    return static_cast<std::uint32_t>(kCellCount - ply());
  }
  [[nodiscard]] bool sorted() const noexcept { return (flags & kSortedBit) != 0; }
};

struct PuctNodeRecord {
  static constexpr std::uint64_t kParentCountMask = 0xFFFFFFFFU;
  static constexpr unsigned kFirstParentShift = 32;

  PositionKey key;
  // The part of the win sum from the node's own evaluations, scaled by PuctEdge::kWinScale: its
  // leaves, and all it had when it lost its edges to a pruning.
  std::int64_t base_win_sum = 0;
  // The edges whose child the node is: their number in the low 32 bits, and the first of them to
  // be linked in the high 32.
  std::uint64_t parents = 0;

  [[nodiscard]] std::uint32_t parent_count() const noexcept {
    return static_cast<std::uint32_t>(parents & kParentCountMask);
  }
  [[nodiscard]] std::uint32_t first_parent() const noexcept {
    return static_cast<std::uint32_t>(parents >> kFirstParentShift);
  }
};

struct alignas(64) PuctNode {
  PuctNodeStats stats;
  PuctNodeShape shape;
  PuctNodeRecord record;
};

static_assert(sizeof(PuctNode) == PuctLayout::kBytesPerNode);

// PUCT's graph (docs/mcts.md, PUCT) in the memory of its layout, kept from one search to the next.
// Nodes fill the arena from its bottom and the edges of each position from its top, each position's
// edges followed by a header, an edge whose child is the position and whose move is their number,
// so that a pruning walks the edges from the top without a list of them.
struct PuctGraph {
  static constexpr std::uint32_t kEdgesPerNode = sizeof(PuctNode) / sizeof(PuctEdge);

  explicit PuctGraph(std::size_t tree_bytes);
  PuctGraph(const PuctGraph&) = delete;
  PuctGraph& operator=(const PuctGraph&) = delete;
  ~PuctGraph();

  [[nodiscard]] std::uint32_t node_count() const noexcept {
    return static_cast<std::uint32_t>(allocation);
  }
  // The lower edge of the space charged to lists, as if each held every move.
  [[nodiscard]] std::uint32_t edge_low() const noexcept {
    return static_cast<std::uint32_t>(allocation >> 32U);
  }
  void set_allocation(std::uint32_t nodes, std::uint32_t low_edge) noexcept {
    allocation = (std::uint64_t{low_edge} << 32U) | nodes;
  }

  [[nodiscard]] PuctNodeStats& stats(std::uint32_t node) const noexcept {
    return nodes[node].stats;
  }
  [[nodiscard]] PuctNodeShape& shape(std::uint32_t node) const noexcept {
    return nodes[node].shape;
  }
  [[nodiscard]] PuctNodeRecord& record(std::uint32_t node) const noexcept {
    return nodes[node].record;
  }

  PuctLayout layout;
  void* memory;
  // A slot holds the table's generation in its top 8 bits, 24 bits of its position's hash, and
  // its node plus 1 in the low 32 bits. Only a slot of the table's generation is in use, so that a
  // new graph empties the table at once.
  std::uint64_t* slots;
  PuctNode* nodes;
  // The arena again, by edges: node i takes the places of edges kEdgesPerNode * i up to the next
  // node's.
  PuctEdge* edges;
  std::uint32_t edge_capacity;
  std::uint64_t generation = 0;
  std::uint32_t root = 0;
  // The node count in the low 32 bits and the charged boundary in the high 32, so that
  // threads take room for either at once and see the same room left. On a cache line of its own,
  // as Nodes::size_ is.
  alignas(64) std::uint64_t allocation = 0;

  // Single-thread lists start at or above the charged boundary. Zero for the full
  // lists shared by multiple threads, which take their space through allocation.
  std::uint32_t packed_low = 0;
  [[nodiscard]] std::uint32_t physical_low() const noexcept {
    return packed_low == 0 ? edge_low() : packed_low;
  }
};

// Searches with PUCT until the budget is spent, judging games against the handicap, on the
// options' threads. The options must name an MCTS net. With a previous root, it continues that
// search's graph if the graph holds the root.
[[nodiscard]] SearchResult search_puct(PuctGraph& graph, const SearchOptions& options,
                                       const Position& root, int handicap_half_points,
                                       const std::optional<Position>& previous_root,
                                       const Budget& budget, const ProgressSink& progress);

// Search::search_explored(): PUCT on one thread from a new graph, with the root explored.
[[nodiscard]] ExploredSearchResult search_puct_explored(
    PuctGraph& graph, const SearchOptions& options, const Position& root, int handicap_half_points,
    std::uint64_t simulations, const RootExploration& exploration);

// Search::check_graph() for PUCT.
[[nodiscard]] PuctGraphReport check_puct_graph(const PuctGraph& graph);

}  // namespace poe2::mcts::detail

#endif  // POE2_MCTS_SEARCH_INTERNAL_HPP
