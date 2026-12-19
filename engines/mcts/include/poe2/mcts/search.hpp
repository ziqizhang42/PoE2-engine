#ifndef POE2_MCTS_SEARCH_HPP
#define POE2_MCTS_SEARCH_HPP

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "poe2/board.hpp"
#include "poe2/engine.hpp"
#include "poe2/mcts/net.hpp"
#include "poe2/minimax/net.hpp"
#include "poe2/move.hpp"

namespace poe2::mcts {

inline constexpr std::size_t kMebibyte = std::size_t{1} << 20U;
inline constexpr std::size_t kDefaultTreeBytes = 256 * kMebibyte;
inline constexpr int kMaximumThreads = 256;

struct PuctPlaySettings {
  double first_play_reduction;
  double policy_temperature;
};

// Native and browser play. The higher reduction with softer priors won with mcts9/g000
// but hurt the earlier linear policy of mcts2/g000 (docs/research-log.md, 2026-12-19).
[[nodiscard]] inline PuctPlaySettings puct_play_settings(const MctsNet& net) noexcept {
  if (net.parameters().policy_residual.has_value()) {
    return {0.3, kSoftPolicyTemperature};
  }
  return {0.2, 1.0};
}

enum class Objective : std::uint8_t {
  kWin,
  kMargin,
};

[[nodiscard]] std::string_view objective_name(Objective objective) noexcept;

// How a simulation judges the position it ends at.
enum class Value : std::uint8_t {
  // The final result of one game of uniformly random moves.
  kPlayout,
  // The pattern-gain net's score, as minimax's leaves use it.
  kNet,
};

[[nodiscard]] std::string_view value_name(Value value) noexcept;

// How a simulation chooses among a node's children.
enum class Selection : std::uint8_t {
  // UCB1 over the children tried so far, one untried move added per visit.
  kUcb1,
  // PUCT considers every legal move using the priors of an MCTS net.
  kPuct,
};

[[nodiscard]] std::string_view selection_name(Selection selection) noexcept;

// How PUCT chooses the move to play after the simulations, including in progress reports.
enum class PuctRootChoice : std::uint8_t {
  kPenalized,  // Mean win rate minus 1 / sqrt(edge visits).
  kMostVisited,
};

// Margins are summed in the units of the net's score, 1/32 of a half-point, so that a net's
// fractional scores add exactly and a playout's margin is a whole number of them.
inline constexpr int kMarginUnitsPerHalfPoint = 32;

// The net's score is the final margin under perfect play at this many empty squares or fewer.
inline constexpr int kExactEmptySquares = 2;

// The chance that the side to move wins, from the net's score for it in half-points, with the
// given number of empty squares (from 3; with fewer the score is exact). Fitted to the built-in
// net, run2/g000.
[[nodiscard]] double win_chance(double score, int empty_squares) noexcept;

struct SearchOptions {
  Objective objective = Objective::kWin;
  Value value = Value::kPlayout;
  // The net of the net value; null selects the built-in net.
  std::shared_ptr<const minimax::Net> net;
  Selection selection = Selection::kUcb1;
  // An MCTS net, which PUCT requires for its priors and values. With UCB1 it gives the net
  // value in place of minimax's net. Either way it needs the net value and the win objective.
  std::shared_ptr<const MctsNet> mcts_net;
  // The constant c of UCB1, mean + c * sqrt(ln(parent visits) / visits), with every mean in
  // [0, 1]. UCT (Kocsis and Szepesvari, 2006) takes sqrt(2) from Auer, Cesa-Bianchi, and
  // Fischer (2002); 0.5 beat it in a gate with random playouts (docs/research-log.md,
  // 2026-12-09).
  double exploration = 0.5;
  // The constant c of PUCT, mean + c * prior * sqrt(parent visits) / (1 + visits) (Silver et al.,
  // 2017, "Mastering the game of Go without human knowledge"). With mcts4/g000, 0.5 to 2 played
  // alike and 1.25 tied 1 (docs/research-log.md, 2026-12-16).
  double puct = 1.0;
  // A child PUCT has not visited counts its parent's mean, for the player choosing, less this.
  // Self-play starts at 0, which the MCTS recipes' commands rely on.
  double first_play_reduction = 0.0;
  // Divide policy logits by this before computing PUCT's priors. Raw inference and
  // self-play use the trained distribution.
  double policy_temperature = 1.0;
  // Each search draws from this seed and the position's hash, so a search of one position for the
  // same number of simulations, from a new tree or from the same reused one, gives the same result.
  std::uint64_t seed = 1;
  // The most memory the tree may take. A full tree is pruned to make room in it (docs/mcts.md,
  // Memory).
  std::size_t tree_bytes = kDefaultTreeBytes;
  // Whether a search continues the tree of the search before it, when its position is that one's
  // or follows it by moves the tree holds, at the same handicap (docs/mcts.md, Tree reuse).
  bool tree_reuse = true;
  // The threads that search each position together, 1 through kMaximumThreads, sharing one tree
  // without locks (docs/mcts.md, Threads). With more than one, a search can return a different
  // result from one run to the next.
  int threads = 1;
  PuctRootChoice puct_root_choice = PuctRootChoice::kPenalized;

  friend bool operator==(const SearchOptions&, const SearchOptions&) = default;
};

inline constexpr std::uint32_t kNoNode = std::numeric_limits<std::uint32_t>::max();

// A node's results are from the point of view of the player who made the move into it, which is
// the side to move at its parent, the player who chooses among it and its siblings.
struct TreeNode {
  Bitboard untried_moves = 0;
  // The sum of the simulations' chances of a win, a draw counting half.
  double win_sum = 0.0;
  // The sum of the simulations' final margins after the handicap, in margin units.
  std::int64_t margin_sum = 0;
  std::uint64_t visits = 0;
  std::uint32_t first_child = kNoNode;
  std::uint32_t next_sibling = kNoNode;
  // The move into the node in the low 8 bits, and above them the simulations that ended in a
  // known draw: a final margin of 0 after the handicap. They share a word, in what was padding: a
  // larger node would hold fewer nodes in the same memory, which would change the result of any
  // search that fills its tree. One word, rather than two bit-fields, lets threads add a draw
  // atomically, by adding kOneDraw to it.
  std::uint64_t move_and_draws = 0;

  static constexpr std::uint64_t kOneDraw = std::uint64_t{1} << 8;

  [[nodiscard]] int move_index() const noexcept { return static_cast<int>(move_and_draws & 0xFFU); }
  [[nodiscard]] std::uint64_t draws() const noexcept { return move_and_draws >> 8U; }
};

static_assert(sizeof(TreeNode) == 48);

// A move of a position in a PUCT search, which searches a graph of positions whose edges are moves,
// one node for every order of the moves that reach a position (docs/mcts.md, PUCT).
struct PuctEdge {
  // Win sums are stored as fixed-point integers scaled by 2^30 (exact for 0, 0.5, and 1, up to
  // 8.5 billion visits before overflow), so threads add to them with one atomic addition instead
  // of a compare-and-swap loop, and a node's conservation invariant is exact.
  static constexpr std::int64_t kWinScale = std::int64_t{1} << 30U;

  // The chooser's sum of win chances over the edge's visits, scaled by kWinScale, a draw counting
  // half: its visits times its child's mean when it last read the child. Its parent's sum counts
  // visits * kWinScale less this.
  std::int64_t win_sum = 0;
  // The simulations through the edge so far (with threads, those in flight included, counted as
  // losses until they finish).
  std::uint64_t visits = 0;
  // The node of the position the move leads to; kNoNode before a simulation first takes the move.
  std::uint32_t child = kNoNode;
  float prior = 0.0F;
  // Low 32 bits of the child's visits when win_sum last synced with it, to skip redundant reads.
  std::uint32_t synced_visits = 0;
  std::uint8_t move = 0;
  // Sync state: 0 clean/unshared, 1 dirty 2-parent edge (needs one sync), 2 shared by 3+ parents
  // (or multi-threaded shared edge; sync when child.visits != synced_visits).
  std::uint8_t shared = 0;
  // Offset from this edge to its slice header (edges_[edge_index + header_offset]).
  std::uint8_t header_offset = 0;
};

static_assert(sizeof(PuctEdge) == 32);

// How a PUCT search lays out the memory its options allow: a table of `slots` words that finds a
// node by its position, and an arena of nodes of kBytesPerNode from its bottom and edges from its
// top. A node needs a slot it shares with few others to be found quickly, so a graph holds at most
// node_limit nodes. The smallest budgets get a table of kMinimumSlots and an arena of one node, so
// that their storage can exceed them.
struct PuctLayout {
  static constexpr std::size_t kBytesPerSlot = 128;
  static constexpr std::size_t kMinimumSlots = 16;
  static constexpr std::size_t kBytesPerNode = 64;
  // The most one simulation adds: a node, and the edges of the empty board with their header. A
  // search prunes before a simulation when less than this is left.
  static constexpr std::size_t kSimulationBytes =
      kBytesPerNode + ((static_cast<std::size_t>(kCellCount) + 1) * sizeof(PuctEdge));

  std::size_t slots = 0;
  std::size_t arena_bytes = 0;
  std::size_t node_limit = 0;

  [[nodiscard]] std::size_t storage_bytes() const noexcept {
    return (slots * sizeof(std::uint64_t)) + arena_bytes;
  }
};

[[nodiscard]] PuctLayout puct_layout(std::size_t tree_bytes) noexcept;

// The index of the edge a PUCT selection takes among `edges`, none of them shared, at a node whose
// exploration is the PUCT constant times the square root of its visits, where an unvisited edge is
// worth first_play plus exploration times its prior, and where `sorted` says that the edges after
// the first are in order of their priors. choose_puct_edge() runs the vector code of the build, and
// choose_puct_edge_portable() the code for every processor, which must agree bit for bit.
[[nodiscard]] std::size_t choose_puct_edge(std::span<const PuctEdge> edges, double puct,
                                           double exploration, double first_play,
                                           bool sorted) noexcept;
[[nodiscard]] std::size_t choose_puct_edge_portable(std::span<const PuctEdge> edges, double puct,
                                                    double exploration, double first_play,
                                                    bool sorted) noexcept;

// What Search::check_graph() finds in a PUCT search's graph between searches.
struct PuctGraphReport {
  std::size_t nodes = 0;
  // The bytes charged to the search budget, counting full move lists.
  std::size_t arena_bytes_used = 0;
  // The arena space occupied by nodes and lists, obsolete prefixes included.
  std::size_t arena_bytes_stored = 0;
  // The nodes with edges.
  std::size_t expanded = 0;
  // The nodes with two parents or more.
  std::size_t transpositions = 0;
  std::size_t shared_edges = 0;
  // The largest difference between a node's win_sum and its own evaluations plus its edges' shares,
  // per visit.
  double largest_win_error = 0.0;
  // The first broken invariant, or empty.
  std::string failure;
};

// The nodes of a tree, in memory taken once for the most it may hold. A node's memory is first
// written when the node is added, as with a vector's reserved memory, but threads can add nodes
// at once with claim().
template <typename Node>
class Nodes final {
 public:
  explicit Nodes(std::size_t capacity);
  Nodes(const Nodes&) = delete;
  Nodes& operator=(const Nodes&) = delete;
  ~Nodes();

  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  // The size while threads may be adding nodes.
  [[nodiscard]] std::size_t size_now() noexcept {
    return std::atomic_ref<std::size_t>{size_}.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] Node& operator[](std::size_t index) noexcept { return nodes_[index]; }
  [[nodiscard]] const Node& operator[](std::size_t index) const noexcept { return nodes_[index]; }
  [[nodiscard]] Node& front() noexcept { return nodes_[0]; }
  [[nodiscard]] const Node& front() const noexcept { return nodes_[0]; }

  void clear() noexcept { size_ = 0; }
  // The caller keeps the size below the capacity.
  void push_back(const Node& node) noexcept;
  // Keeps the first `size` nodes.
  void shrink(std::size_t size) noexcept { size_ = size; }
  // Takes the places of `count` nodes in a row for one of several threads, which then writes the
  // nodes there, and returns the first, or kNoNode when the tree has no room for them. Safe to
  // call from several threads at once.
  [[nodiscard]] std::uint32_t claim(std::size_t count = 1) noexcept;
  // Writes a node at a place claim() took.
  void write(std::uint32_t index, const Node& node) noexcept;

 private:
  Node* nodes_;
  std::size_t capacity_;
  // On a cache line of its own: threads claim places with every position they add, and each
  // claim took the line from the others, which read the nodes' address beside it with every node
  // they touched (64 bytes, the line of x86-64 and of this machine's Arm and WebAssembly hosts).
  alignas(64) std::size_t size_ = 0;
};

using TreeNodes = Nodes<TreeNode>;

namespace detail {
struct PuctGraph;
}  // namespace detail

// A move at the root, from the point of view of the side to move there.
struct RootMove {
  Move move;
  std::uint64_t visits = 0;
  // The mean chance of a win, a draw counting half.
  double win_rate = 0.0;
  // The share of the simulations that ended in a known draw: a game played out to a final margin
  // of 0 after the handicap, or a position the net value scores exactly at 0.
  double draw_rate = 0.0;
  // The mean final margin, in half-points after the handicap. PUCT keeps none, and gives 0.
  double mean_margin = 0.0;
  // The move, then the most visited move from each position after it, the lower square index
  // first among equal visits, as far as the tree goes.
  std::vector<Move> principal_variation;

  [[nodiscard]] static bool by_visits(const RootMove& left, const RootMove& right) noexcept {
    if (left.visits != right.visits) {
      return left.visits > right.visits;
    }
    return square_index(left.move.square) < square_index(right.move.square);
  }

  friend bool operator==(const RootMove&, const RootMove&) = default;
};

struct SearchResult {
  std::optional<Move> best_move;
  // The chosen move first, then the others by visits. PUCT lists only visited moves and
  // breaks ties in penalized score by visits, then by lower square index.
  std::vector<RootMove> root_moves;
  // The best move's.
  std::vector<Move> principal_variation;
  std::uint64_t simulations = 0;
  // The root's visits from earlier searches, when the search continued their tree. A simulation
  // limit counts them with the search's own simulations.
  std::uint64_t reused_visits = 0;
  std::size_t tree_nodes = 0;
  // The times the search pruned its tree to make room in it, when it was full.
  std::uint64_t prunings = 0;
  // The mean and the largest number of moves from the root to where the search's simulations
  // left the tree: the node each one added, or the node where it found no room or no move. They
  // are Lc0's depth and seldepth.
  double average_depth = 0.0;
  int selective_depth = 0;
  // average_depth in hundredths, rounded down. It is computed from the counts in integers, so the
  // engine's reports and the browser package give the same two decimals on every device.
  std::uint64_t average_depth_hundredths = 0;
  // The lowest and highest final margins of the search's simulations, for player one, in
  // half-points. PUCT keeps none, and gives 0.
  double lowest_margin = 0.0;
  double highest_margin = 0.0;

  friend bool operator==(const SearchResult&, const SearchResult&) = default;
};

// How self-play explores the root of a full search (docs/mcts-data.md, Root exploration). The net's
// priors stay in the graph as the net gave them; the root's moves are selected with
// prior' = (1 - noise_weight) * prior + noise_weight * noise[square] in their place (Silver et
// al., 2017, "Mastering the game of Go without human knowledge").
struct RootExploration {
  double noise_weight = 0.0;
  // By square, summing to 1 over the legal moves.
  std::array<double, kCellCount> noise{};
  // KataGo's forced playouts (Wu, 2019, "Accelerating Self-Play Learning in Go"): a root move with
  // prior' > 0 and fewer visits than floor(sqrt(forced_playouts * prior' * the visits of the
  // root's moves so far)) is selected before any other, the lower square first. 0 forces none.
  double forced_playouts = 0.0;
  // The first-play reduction of the root's unvisited moves, in place of the options'.
  double first_play_reduction = 0.0;
};

struct ExploredSearchResult {
  SearchResult result;
  // The net's prior of each root move, by square, as the graph keeps it after the search.
  std::array<double, kCellCount> priors{};

  friend bool operator==(const ExploredSearchResult&, const ExploredSearchResult&) = default;
};

// How often a search with a progress sink reports at least, as long as it runs.
inline constexpr std::chrono::milliseconds kProgressInterval{500};

// Receives what a search would return if it stopped then. A search reports after a simulation
// that makes another move the most visited (the first simulation included), and after a
// simulation when kProgressInterval has passed since the start or its last report, checked every
// 64 simulations. A report only reads the tree, so a search returns the same result with or
// without a sink. With PUCT the chosen move can change between reports even if the most
// visited move stays the same.
using ProgressSink = std::function<void(const SearchResult&)>;

class Search final {
 public:
  // Throws std::invalid_argument for PUCT without an MCTS net, the net value, and the win
  // objective, or for an MCTS net with UCB1.
  explicit Search(const SearchOptions& options);
  Search(const Search&) = delete;
  Search& operator=(const Search&) = delete;
  ~Search();

  [[nodiscard]] const SearchOptions& options() const noexcept;
  // The net of the net value, the built-in net when the options name none.
  [[nodiscard]] const minimax::Net& net() const noexcept;
  // The net of PUCT; null with UCB1.
  [[nodiscard]] const MctsNet* mcts_net() const noexcept { return options_.mcts_net.get(); }
  [[nodiscard]] std::size_t node_capacity() const noexcept;
  [[nodiscard]] std::size_t tree_storage_bytes() const noexcept;

  // Stops at the simulation limit, the time limit, or the depth limit, whichever comes first. The
  // simulation limit counts the root's visits, a reused tree's included, so a search whose reused
  // root has as many runs no simulation. The depth limit stops a search once its simulations'
  // average_depth reaches it; a depth they never reach leaves the search to the other limits.
  // Without a simulation or time limit it searches nothing and names the first legal move. A game
  // is won or lost by its final margin after Player 2's handicap, in half-points, which an MCTS
  // net's value reads too; a search with an MCTS net throws std::invalid_argument for a handicap
  // beyond kLargestNetHandicapHalfPoints either way.
  [[nodiscard]] SearchResult search(const Position& position, const engine::EngineLimits& limits,
                                    int handicap_half_points = kStandardHandicapHalfPoints,
                                    const ProgressSink& progress = {});

  // Searches for `simulations` simulations from a new graph, as search() does except at the root,
  // which `exploration` explores. Throws std::invalid_argument without PUCT on one thread, for no
  // simulations, or for a position without a move.
  [[nodiscard]] ExploredSearchResult search_explored(const Position& position,
                                                     std::uint64_t simulations,
                                                     int handicap_half_points,
                                                     const RootExploration& exploration);

  // Forgets the tree, so that the next search starts a new one, as a new Search's does.
  void new_game() noexcept;

  // Checks the invariants of PUCT's graph (docs/mcts.md, PUCT), between searches; for tests. An
  // empty report with UCB1.
  [[nodiscard]] PuctGraphReport check_graph() const;

 private:
  SearchOptions options_;
  std::shared_ptr<const minimax::Net> net_;
  std::size_t node_capacity_;
  // UCB1's tree, empty with PUCT, and PUCT's graph, null with UCB1.
  TreeNodes nodes_;
  std::unique_ptr<detail::PuctGraph> graph_;
  // The position and handicap of the tree's root, once a search has built a tree.
  std::optional<Position> tree_root_;
  int tree_handicap_half_points_ = kStandardHandicapHalfPoints;
};

}  // namespace poe2::mcts

#endif  // POE2_MCTS_SEARCH_HPP
