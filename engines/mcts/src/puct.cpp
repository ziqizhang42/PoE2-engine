#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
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

namespace poe2::mcts {

namespace {

// A table at most 65% full finds a position in about 2 probes on average with linear probing
// (Knuth, The Art of Computer Programming, vol. 3, 6.4).
constexpr std::size_t kLoadNumerator = 13;
constexpr std::size_t kLoadDenominator = 20;

}  // namespace

PuctLayout puct_layout(std::size_t tree_bytes) noexcept {
  PuctLayout layout;
  layout.slots =
      std::bit_floor(std::max(tree_bytes / PuctLayout::kBytesPerSlot, PuctLayout::kMinimumSlots));
  const std::size_t slot_bytes = layout.slots * sizeof(std::uint64_t);
  const std::size_t arena =
      tree_bytes > slot_bytes
          ? (tree_bytes - slot_bytes) / PuctLayout::kBytesPerNode * PuctLayout::kBytesPerNode
          : 0;
  layout.arena_bytes = std::max(arena, PuctLayout::kBytesPerNode);
  layout.node_limit = std::min(layout.slots * kLoadNumerator / kLoadDenominator,
                               layout.arena_bytes / PuctLayout::kBytesPerNode);
  return layout;
}

namespace detail {

namespace {

// The first edge of a node whose edges a thread is adding or sorting: until it is done, other
// threads judge the node as a leaf.
constexpr std::uint32_t kAddingEdges = kNoNode - 1;

static_assert(kMaximumTreeMegabytes * kMebibyte / sizeof(PuctEdge) < kAddingEdges);

constexpr std::uint32_t kEdgesPerNode = PuctGraph::kEdgesPerNode;

constexpr auto kSimulationRoom =
    static_cast<std::uint32_t>(PuctLayout::kSimulationBytes / sizeof(PuctEdge));

constexpr std::uint64_t kSlotIndexMask = 0xFFFFFFFFU;
constexpr unsigned kSlotTagShift = 32;
constexpr std::uint64_t kSlotTagMask = 0xFFFFFFU;
constexpr unsigned kSlotGenerationShift = 56;
constexpr std::uint64_t kLastGeneration = 0xFFU;

// Below this, an edge's prior times the PUCT constant is too small to be sure that the first
// unvisited edge in order of priors beats every edge after it.
constexpr double kStrictPriorMargin = 2e-6;

constexpr std::int64_t kWinScale = PuctEdge::kWinScale;
constexpr double kWinScaleDouble = static_cast<double>(kWinScale);
constexpr double kInvWinScale = 1.0 / kWinScaleDouble;

[[nodiscard]] std::int64_t scale_win(double value) noexcept {
  return static_cast<std::int64_t>(std::llrint(value * kWinScaleDouble));
}

static_assert(sizeof(PuctNode) % sizeof(PuctEdge) == 0);

// The places of edges that `nodes` nodes take in the arena.
[[nodiscard]] std::uint32_t node_edges(std::uint32_t nodes) noexcept {
  return nodes * kEdgesPerNode;
}

// SplitMix64's finalizer (Steele, Lea, and Flood, 2014) over both words of the key: the table
// needs a position's hash only when a simulation first takes a move, so it is computed from the
// key there rather than kept up to date with every move.
[[nodiscard]] std::uint64_t key_hash(const PositionKey& key) noexcept {
  std::uint64_t mixed = key.low ^ (key.high * 0x9e3779b97f4a7c15ULL);
  mixed = (mixed ^ (mixed >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  mixed = (mixed ^ (mixed >> 27U)) * 0x94d049bb133111ebULL;
  return mixed ^ (mixed >> 31U);
}

[[nodiscard]] std::uint64_t slot_tag(std::uint64_t hash) noexcept {
  return (hash >> 40U) & kSlotTagMask;
}

[[nodiscard]] std::uint32_t slot_node(std::uint64_t slot) noexcept {
  return static_cast<std::uint32_t>((slot & kSlotIndexMask) - 1U);
}

// Counts below 2^53 convert exactly, and a signed conversion is one instruction on x86-64.
[[nodiscard]] double as_double(std::uint64_t count) noexcept {
  return static_cast<double>(static_cast<std::int64_t>(count));
}

// An edge's win sum (PuctEdge::win_sum) when its child has other parents. Kept out of line so the
// compiler does not if-convert the division onto unshared edges' critical path.
[[gnu::noinline]] std::int64_t shared_edge_win_sum(std::uint64_t visits, std::int64_t child_win_sum,
                                                   std::uint64_t child_visits) noexcept {
  const double scaled =
      as_double(visits) * (static_cast<double>(child_win_sum) / as_double(child_visits));
  const auto rounded = static_cast<std::int64_t>(std::llrint(scaled));
  return std::clamp<std::int64_t>(rounded, 0, static_cast<std::int64_t>(visits) * kWinScale);
}

// An edge's win sum (PuctEdge::win_sum) for its visits, from its child's. A child reached only
// through the edge has as many visits, and its own win sum, exactly.
[[nodiscard]] std::int64_t edge_win_sum(std::uint64_t visits, std::int64_t child_win_sum,
                                        std::uint64_t child_visits) noexcept {
  if (visits == child_visits) {
    return child_win_sum;
  }
  return shared_edge_win_sum(visits, child_win_sum, child_visits);
}

[[nodiscard]] Player player_of(int index) noexcept {
  return index == 0 ? Player::kOne : Player::kTwo;
}

template <bool Threads, typename Field>
[[nodiscard]] Field read(const Field& field) noexcept {
  if constexpr (Threads) {
    return load(field);
  } else {
    return field;
  }
}

// The simulations through an edge so far, those in flight included.
template <bool Threads>
[[nodiscard]] std::uint64_t edge_started(const PuctEdge& edge) noexcept {
  return read<Threads>(edge.visits);
}

// The edge PUCT selects among [first, end): the highest of mean + exploration * prior / (1 +
// visits) for a visited edge (scaled by kWinScale: `exploration` and `first_play()` are passed
// scaled by kWinScale), with simulations in flight counted as losses, and of first_play() +
// exploration * prior for an unvisited one, the lower square on a tie. With `sorted`, an unvisited
// edge is worth at least every one after it once its prior passes the margin, so the scan stops
// there. On one thread, [first, visited_end) are all visited and already synced before this call.
// On threads, `sync(index)` brings a shared edge's win sum up to date before it is read. The
// vector code takes the visited edges at the start a few at a time, and gives the same choice as
// the scalar code bit for bit: the same operations in the same order, without fused multiply-adds.
template <bool Threads, bool Vector, typename Sync, typename FirstPlay>
[[nodiscard]] std::uint32_t choose_edge(const PuctEdge* edges, std::uint32_t first,
                                        std::uint32_t visited_end, std::uint32_t end, double puct,
                                        double exploration, bool sorted, Sync&& sync,
                                        FirstPlay&& first_play) {
  std::uint32_t best = first;
  int best_move = kCellCount;
  double best_value = -std::numeric_limits<double>::infinity();
  const auto consider = [&](std::uint32_t index, double value) {
    const int move = edges[index].move;
    if (value > best_value || (value == best_value && move < best_move)) {
      best = index;
      best_value = value;
      best_move = move;
    }
  };
  const auto sync_shared2 = [&](std::uint32_t index) {
    if constexpr (Threads) {
      if ((read<Threads>(edges[index].shared) | read<Threads>(edges[index + 1].shared)) != 0) {
        if (read<Threads>(edges[index].shared) != 0) {
          sync(index);
        }
        if (read<Threads>(edges[index + 1].shared) != 0) {
          sync(index + 1);
        }
      }
    }
  };
  const auto sync_shared4 = [&](std::uint32_t index) {
    if constexpr (Threads) {
      if ((read<Threads>(edges[index].shared) | read<Threads>(edges[index + 1].shared) |
           read<Threads>(edges[index + 2].shared) | read<Threads>(edges[index + 3].shared)) != 0) {
        if (read<Threads>(edges[index].shared) != 0) {
          sync(index);
        }
        if (read<Threads>(edges[index + 1].shared) != 0) {
          sync(index + 1);
        }
        if (read<Threads>(edges[index + 2].shared) != 0) {
          sync(index + 2);
        }
        if (read<Threads>(edges[index + 3].shared) != 0) {
          sync(index + 3);
        }
      }
    }
  };

#if defined(__SSE2__) || defined(__wasm_simd128__)
  // Two edges at once if both are visited, which returns whether they were.
  const auto choose_pair = [&](std::uint32_t index) {
    const std::uint64_t n0 = edge_started<Threads>(edges[index]);
    const std::uint64_t n1 = edge_started<Threads>(edges[index + 1]);
    if constexpr (Threads) {
      if ((n0 == 0) | (n1 == 0)) {
        return false;
      }
      sync_shared2(index);
    } else if ((n0 == 0) | (n1 == 0)) {
      return false;
    }
    const auto w0 = static_cast<double>(read<Threads>(edges[index].win_sum));
    const auto w1 = static_cast<double>(read<Threads>(edges[index + 1].win_sum));
    const auto p0 = static_cast<double>(edges[index].prior);
    const auto p1 = static_cast<double>(edges[index + 1].prior);
    // NOLINTBEGIN(portability-simd-intrinsics): the scalar code below covers other processors.
#if defined(__wasm_simd128__)
    const v128_t v_visits = wasm_f64x2_make(as_double(n0), as_double(n1));
    const v128_t v_mean = wasm_f64x2_div(wasm_f64x2_make(w0, w1), v_visits);
    const v128_t v_term =
        wasm_f64x2_div(wasm_f64x2_mul(wasm_f64x2_splat(exploration), wasm_f64x2_make(p0, p1)),
                       wasm_f64x2_add(wasm_f64x2_splat(1.0), v_visits));
    const v128_t v_value = wasm_f64x2_add(v_mean, v_term);
    const int mask = wasm_i64x2_bitmask(wasm_f64x2_ge(v_value, wasm_f64x2_splat(best_value)));
    if ((mask & 1) != 0) {
      consider(index, wasm_f64x2_extract_lane(v_value, 0));
    }
    if ((mask & 2) != 0) {
      consider(index + 1, wasm_f64x2_extract_lane(v_value, 1));
    }
#elif defined(__SSE2__)
    const __m128d v_visits = _mm_set_pd(as_double(n1), as_double(n0));
    const __m128d v_mean = _mm_div_pd(_mm_set_pd(w1, w0), v_visits);
    const __m128d v_term = _mm_div_pd(_mm_mul_pd(_mm_set1_pd(exploration), _mm_set_pd(p1, p0)),
                                      _mm_add_pd(_mm_set1_pd(1.0), v_visits));
    const __m128d v_value = _mm_add_pd(v_mean, v_term);
    const int mask = _mm_movemask_pd(_mm_cmpge_pd(v_value, _mm_set1_pd(best_value)));
    if (mask != 0) {
      alignas(16) std::array<double, 2> values{};
      _mm_store_pd(values.data(), v_value);
      if ((mask & 1) != 0) {
        consider(index, values[0]);
      }
      if ((mask & 2) != 0) {
        consider(index + 1, values[1]);
      }
    }
#endif
    // NOLINTEND(portability-simd-intrinsics)
    return true;
  };
#endif

  std::uint32_t index = first;
  if constexpr (Vector) {
    // NOLINTBEGIN(portability-simd-intrinsics): the scalar code below covers other processors.
#if defined(__AVX2__)
    const __m256d v_exploration = _mm256_set1_pd(exploration);
    const __m256d v_ones = _mm256_set1_pd(1.0);
    const std::uint32_t vec_end = Threads ? end : visited_end;
    for (; index + 4 <= vec_end; index += 4) {
      const std::uint64_t n0 = edge_started<Threads>(edges[index]);
      const std::uint64_t n1 = edge_started<Threads>(edges[index + 1]);
      const std::uint64_t n2 = edge_started<Threads>(edges[index + 2]);
      const std::uint64_t n3 = edge_started<Threads>(edges[index + 3]);
      if constexpr (Threads) {
        if ((n0 == 0) | (n1 == 0) | (n2 == 0) | (n3 == 0)) {
          break;
        }
        sync_shared4(index);
      }
#if defined(__AVX512VL__) && defined(__AVX512DQ__)
      const __m256d v_visits = _mm256_cvtepi64_pd(
          _mm256_set_epi64x(static_cast<long long>(n3), static_cast<long long>(n2),
                            static_cast<long long>(n1), static_cast<long long>(n0)));
      const __m256d v_win = _mm256_cvtepi64_pd(
          _mm256_set_epi64x(static_cast<long long>(read<Threads>(edges[index + 3].win_sum)),
                            static_cast<long long>(read<Threads>(edges[index + 2].win_sum)),
                            static_cast<long long>(read<Threads>(edges[index + 1].win_sum)),
                            static_cast<long long>(read<Threads>(edges[index].win_sum))));
#else
      const __m256d v_visits =
          _mm256_set_pd(as_double(n3), as_double(n2), as_double(n1), as_double(n0));
      const __m256d v_win =
          _mm256_set_pd(static_cast<double>(read<Threads>(edges[index + 3].win_sum)),
                        static_cast<double>(read<Threads>(edges[index + 2].win_sum)),
                        static_cast<double>(read<Threads>(edges[index + 1].win_sum)),
                        static_cast<double>(read<Threads>(edges[index].win_sum)));
#endif
      const __m256d v_prior = _mm256_set_pd(
          static_cast<double>(edges[index + 3].prior), static_cast<double>(edges[index + 2].prior),
          static_cast<double>(edges[index + 1].prior), static_cast<double>(edges[index].prior));
      const __m256d v_mean = _mm256_div_pd(v_win, v_visits);
      const __m256d v_term =
          _mm256_div_pd(_mm256_mul_pd(v_exploration, v_prior), _mm256_add_pd(v_ones, v_visits));
      const __m256d v_value = _mm256_add_pd(v_mean, v_term);
      const int mask =
          _mm256_movemask_pd(_mm256_cmp_pd(v_value, _mm256_set1_pd(best_value), _CMP_GE_OQ));
      if (mask != 0) {
        alignas(32) std::array<double, 4> values{};
        _mm256_store_pd(values.data(), v_value);
        for (std::uint32_t lane = 0; lane < 4; ++lane) {
          if ((mask & (1 << lane)) != 0) {
            consider(index + lane, values[lane]);
          }
        }
      }
    }
#endif
#if defined(__AVX2__)
    if (index + 2 <= end && choose_pair(index)) {
      index += 2;
    }
#elif defined(__SSE2__) || defined(__wasm_simd128__)
    while (index + 2 <= end && choose_pair(index)) {
      index += 2;
    }
#endif
    // NOLINTEND(portability-simd-intrinsics)
  }

  bool first_play_read = false;
  double first_play_value = 0.0;
  for (; index < end; ++index) {
    const PuctEdge& edge = edges[index];
    const std::uint64_t visits = edge_started<Threads>(edge);
    if (visits == 0) {
      if (!first_play_read) {
        first_play_value = first_play();
        first_play_read = true;
      }
      const auto prior = static_cast<double>(edge.prior);
      consider(index, first_play_value + (exploration * prior));
      if (sorted && puct * prior > kStrictPriorMargin) [[likely]] {
        break;
      }
      continue;
    }
    if constexpr (Threads) {
      if (read<Threads>(edge.shared) != 0) {
        sync(index);
      }
    }
    const double count = as_double(visits);
    const double mean = static_cast<double>(read<Threads>(edge.win_sum)) / count;
    consider(index, mean + (exploration * edge.prior / (1.0 + count)));
  }
  return best;
}

template <bool Vector>
[[nodiscard]] std::size_t choose_unshared(std::span<const PuctEdge> edges, double puct,
                                          double exploration, double first_play,
                                          bool sorted) noexcept {
  std::uint32_t visited = 0;
  while (visited < edges.size() && edges[visited].visits != 0) {
    ++visited;
  }
  return choose_edge<false, Vector>(
      edges.data(), 0, visited, static_cast<std::uint32_t>(edges.size()), puct,
      exploration * kWinScaleDouble, sorted, [](std::uint32_t) {},
      [first_play] { return first_play * kWinScaleDouble; });
}

// What a simulation found where it left the graph.
struct Judgement {
  // Player one's chance of winning.
  double player_one_win = 0.0;
  // A finished game with a final margin of 0 after the handicap.
  bool draw = false;
};

// The nodes a pruning keeps, all to begin with, and where each goes: the kept nodes keep their
// order and move down over the removed ones, so a node's new index is the number of kept nodes
// before it. It takes 12 bytes for every 64 nodes.
class NodeMarks final {
 public:
  explicit NodeMarks(std::size_t nodes)
      : words_((nodes + 63) / 64, ~std::uint64_t{0}), counts_(words_.size()) {
    if (nodes % 64 != 0) {
      words_.back() = (std::uint64_t{1} << (nodes % 64)) - 1;
    }
  }

  void clear() noexcept { std::ranges::fill(words_, 0); }

  void keep(std::uint32_t node) noexcept { words_[node / 64] |= bit(node); }

  [[nodiscard]] bool kept(std::uint32_t node) const noexcept {
    return (words_[node / 64] & bit(node)) != 0;
  }

  // Counts the kept nodes, after the last change and before the first new_index().
  void count() noexcept {
    std::uint32_t total = 0;
    for (std::size_t word = 0; word < words_.size(); ++word) {
      counts_[word] = total;
      total += static_cast<std::uint32_t>(std::popcount(words_[word]));
    }
    size_ = total;
  }

  [[nodiscard]] std::uint32_t new_index(std::uint32_t node) const noexcept {
    return counts_[node / 64] +
           static_cast<std::uint32_t>(std::popcount(words_[node / 64] & (bit(node) - 1)));
  }

  [[nodiscard]] std::uint32_t size() const noexcept { return size_; }

 private:
  [[nodiscard]] static std::uint64_t bit(std::uint32_t node) noexcept {
    return std::uint64_t{1} << (node % 64);
  }

  std::vector<std::uint64_t> words_;
  std::vector<std::uint32_t> counts_;
  std::uint32_t size_ = 0;
};

constexpr std::uint32_t kPrefix = 4;
constexpr std::uint8_t kCompact = PuctNodeShape::kCompactBit;
// Only a list header uses this marker. Its old prefix is skipped during packing.
constexpr std::uint8_t kObsolete = 3;

[[nodiscard]] std::uint32_t stored_edge_count(const PuctNodeShape& node) noexcept {
  return (node.flags & kCompact) != 0 ? kPrefix : node.edge_count();
}

// A larger key wins. Non-negative finite floats sort in the order of their bits.
[[nodiscard]] std::uint64_t move_key(float prior, std::uint8_t move) noexcept {
  return (static_cast<std::uint64_t>(std::bit_cast<std::uint32_t>(prior)) << 8U) |
         static_cast<std::uint64_t>(kCellCount - 1 - move);
}

[[nodiscard]] float key_prior(std::uint64_t key) noexcept {
  return std::bit_cast<float>(static_cast<std::uint32_t>(key >> 8U));
}

[[nodiscard]] std::uint8_t key_move(std::uint64_t key) noexcept {
  return static_cast<std::uint8_t>(kCellCount - 1 - static_cast<int>(key & 0xFFU));
}

class PuctSearch final {
 public:
  // Continues the graph of the previous root if it holds the root, and otherwise starts a new one.
  PuctSearch(PuctGraph& graph, const SearchOptions& options, const Position& root,
             int handicap_half_points, const std::optional<Position>& previous_root)
      : graph_{graph},
        slots_{graph.slots},
        nodes_{graph.nodes},
        edges_{graph.edges},
        slot_mask_{graph.layout.slots - 1},
        options_{options},
        net_{*options.mcts_net},
        handicap_half_points_{handicap_half_points},
        root_bits_{root.board().bits(Player::kOne), root.board().bits(Player::kTwo)},
        root_mover_{player_index(root.side_to_move())} {
    const PositionKey key = root.key();
    const std::uint32_t reused = previous_root.has_value() ? find(key, key_hash(key)) : kNoNode;
    if (reused == kNoNode) {
      start_graph(key, root.ply());
      return;
    }
    make_root(reused);
    reused_visits_ = stats(graph_.root).visits;
    best_edge_ = most_visited_edge(graph_.root);
  }

  [[nodiscard]] std::uint64_t simulations() const noexcept { return simulations_; }

  [[nodiscard]] std::uint64_t reused_visits() const noexcept { return reused_visits_; }

  [[nodiscard]] std::uint64_t depth_sum() const noexcept { return depth_sum_; }

  // Explores the root as `exploration` says in the simulations of run_simulation<true>().
  void explore_root(const RootExploration& exploration) noexcept { exploration_ = &exploration; }

  // The net's prior of each move of the root, by square.
  void root_priors(std::array<double, kCellCount>& priors) const noexcept {
    const PuctNodeShape& root = shape(graph_.root);
    if (root.first_edge == kNoNode) {
      return;
    }
    for (std::uint32_t index = root.first_edge; index < root.first_edge + root.edge_count();
         ++index) {
      priors[edges_[index].move] = static_cast<double>(edges_[index].prior);
    }
  }

  // Returns whether the simulation made another move the most visited at the root. With Explore,
  // the root's moves are selected as explore_root() set.
  template <bool Explore = false>
#ifdef __EMSCRIPTEN__
  // Kept out of line in WebAssembly so browser JITs tier up the hot simulation function by call
  // count within a millisecond rather than waiting for on-stack replacement.
  [[gnu::noinline]]
#endif
  bool run_simulation() {
    if (can_make_room_ && !has_room(kSimulationRoom)) {
      make_room();
    }
    std::array<Bitboard, 2> bits = root_bits_;
    int mover = root_mover_;
    std::uint32_t node = graph_.root;
    Path path;
    path.nodes[0] = node;
    std::size_t depth = 0;
    Judgement judgement;
    while (true) {
      const PuctNodeShape& current = shape(node);
      const int ply = current.ply();
      if (ply == kCellCount) {
        judgement = judge_finished(bits);
        break;
      }
      if (current.first_edge == kNoNode) {
        judgement = judge_and_expand(node, bits, mover, ply);
        break;
      }
      std::uint32_t edge_index =
          Explore && depth == 0 ? select_explored_root_edge() : select_edge(node);
      if ((current.flags & kCompact) != 0 && edge_index + 1 == current.first_edge + kPrefix) {
        edge_index = materialize(node, bits, mover, ply, path, depth);
      }
      PuctEdge& edge = edges_[edge_index];
      std::uint32_t child = edge.child;
      const Bitboard stone = Bitboard{1} << edge.move;
      bits[static_cast<std::size_t>(mover)] |= stone;
      if (child == kNoNode) {
        child = link(edge_index, node, make_position_key(bits[0], bits[1], player_of(mover ^ 1)),
                     ply + 1);
        if (child == kNoNode) {
          bits[static_cast<std::size_t>(mover)] &= ~stone;
          judgement = judge_by_net(bits, mover, ply);
          break;
        }
      }
      mover ^= 1;
      path.edges[depth] = edge_index;
      path.nodes[++depth] = child;
      node = child;
    }

    back_up(path, depth, judgement);
    ++simulations_;
    depth_sum_ += depth;
    selective_depth_ = std::max(selective_depth_, depth);
    return depth > 0 && make_best_if_most_visited(path.edges[0]);
  }

  // Expands an unexpanded root once before helper threads start, so they spread across its edges
  // immediately instead of contending on root evaluation while one thread expands it.
  void expand_root_for_threads(const Budget& budget) {
    PuctNodeShape& root = shape(graph_.root);
    if (root.first_edge == kNoNode && stats(graph_.root).visits < budget.visit_limit() &&
        !budget.out_of_time()) {
      const int ply = root.ply();
      const auto count = static_cast<std::uint32_t>(kCellCount - ply);
      const bool expand = has_room(count + 1);
      LeafEvaluation eval;
      net_.evaluate_leaf(root_bits_[0], root_bits_[1], player_of(root_mover_), ply,
                         handicap_half_points_, expand, eval, options_.policy_temperature);
      if (expand) {
        const std::uint32_t first = claim_edges(count + 1);
        add_edges_sorted(graph_.root, eval, first);
        root.first_edge = first;
        root.flags |= PuctNodeShape::kSortedBit;
      }
      Path path;
      path.nodes[0] = graph_.root;
      back_up(path, 0, judge_by_value(eval.value_logit, player_of(root_mover_)));
    }
    cache_root_shape();
  }

  // One simulation among threads, or false once the root has the visits the budget allows
  // (run_on_threads). A simulation counts its visit on each edge and child on its way down,
  // before its result (virtual loss), so backup updates only win sums. A node's edges are added by
  // the one thread that first reaches it; a thread that reaches it while they are being added
  // judges it as a leaf.
#ifdef __EMSCRIPTEN__
  [[gnu::noinline]]
#endif
  bool simulate_on_threads(Worker& worker, std::uint64_t limit) {
    const std::atomic_ref<std::uint64_t> root_visits{stats(graph_.root).visits};
    if (root_visits.fetch_add(1, std::memory_order_relaxed) >= limit) {
      root_visits.fetch_sub(1, std::memory_order_relaxed);
      return false;
    }
    std::array<Bitboard, 2> bits = root_bits_;
    int mover = root_mover_;
    std::uint32_t node = graph_.root;
    Path path;
    path.nodes[0] = node;
    std::size_t depth = 0;
    Judgement judgement;
    while (true) {
      const int ply = depth == 0 ? root_ply_ : shape(node).ply();
      if (ply == kCellCount) {
        judgement = judge_finished(bits);
        break;
      }
      const std::uint32_t first = (depth == 0 && root_first_edge_ < kAddingEdges)
                                      ? root_first_edge_
                                      : std::atomic_ref<std::uint32_t>{shape(node).first_edge}.load(
                                            std::memory_order_acquire);
      if (first >= kAddingEdges) {
        judgement = judge_and_expand_on_threads(node, bits, mover, ply, first == kNoNode);
        break;
      }
      const std::uint32_t edge_index = select_edge_on_threads(node, first, ply);
      if (edge_index == kNoNode) {
        judgement = judge_by_net(bits, mover, ply);
        break;
      }
      PuctEdge& edge = edges_[edge_index];
      std::uint32_t child =
          std::atomic_ref<std::uint32_t>{edge.child}.load(std::memory_order_acquire);
      const Bitboard stone = Bitboard{1} << edge.move;
      bits[static_cast<std::size_t>(mover)] |= stone;
      if (child == kNoNode) {
        child = link_on_threads(edge_index, node,
                                make_position_key(bits[0], bits[1], player_of(mover ^ 1)), ply + 1);
        if (child == kNoNode) {
          bits[static_cast<std::size_t>(mover)] &= ~stone;
          judgement = judge_by_net(bits, mover, ply);
          break;
        }
      }
      std::atomic_ref<std::uint64_t>{edge.visits}.fetch_add(1, std::memory_order_relaxed);
      std::atomic_ref<std::uint64_t>{stats(child).visits}.fetch_add(1, std::memory_order_relaxed);
      mover ^= 1;
      path.edges[depth] = edge_index;
      path.nodes[++depth] = child;
      node = child;
    }

    back_up_on_threads(path, depth, judgement);
    worker.count(depth);
    return true;
  }

  // Whether the calling thread should prune the graph before its next simulation: when a thread
  // found no room for a node or a position's edges, or when the room left might not hold one
  // simulation's, the point at which one thread prunes.
  [[nodiscard]] bool needs_room() noexcept {
    if (!can_make_room_) {
      return false;
    }
    if (full_.load(std::memory_order_relaxed)) {
      return true;
    }
    const std::uint64_t allocation =
        std::atomic_ref<std::uint64_t>{graph_.allocation}.load(std::memory_order_relaxed);
    return !fits(allocation, kSimulationRoom) ||
           static_cast<std::uint32_t>(allocation) + 1 > graph_.layout.node_limit;
  }

  // Prunes the graph while no other thread searches.
  void make_room_on_threads() {
    full_.store(false, std::memory_order_relaxed);
    sync_root_edges();
    make_room();
    cache_root_shape();
  }

  // Whether another move is the most visited at the root since the last look.
  [[nodiscard]] bool make_best_most_visited() {
    const std::uint32_t best = most_visited_edge(graph_.root);
    if (best == best_edge_) {
      return false;
    }
    best_edge_ = best;
    return true;
  }

  // Gathers what the threads have done so far into the counts the result reads.
  void count_threads_work(const Workers& workers) {
    simulations_ = load(stats(graph_.root).visits) - reused_visits_;
    depth_sum_ = 0;
    for (const std::unique_ptr<Worker>& worker : workers) {
      depth_sum_ += worker->depth_sum.load(std::memory_order_relaxed);
      selective_depth_ = std::max<std::size_t>(
          selective_depth_, worker->selective_depth.load(std::memory_order_relaxed));
    }
  }

  // After the threads have stopped.
  void finish_on_threads() {
    sync_root_edges();
    best_edge_ = most_visited_edge(graph_.root);
  }

  // Threads may be searching, so the graph is read as simulate_on_threads() reads it.
  [[nodiscard]] SearchResult result() const {
    const std::uint64_t allocation =
        std::atomic_ref<std::uint64_t>{graph_.allocation}.load(std::memory_order_relaxed);
    SearchResult result{.simulations = simulations_,
                        .reused_visits = reused_visits_,
                        .tree_nodes = static_cast<std::uint32_t>(allocation),
                        .prunings = prunings_};
    if (simulations_ > 0) {
      result.average_depth = static_cast<double>(depth_sum_) / static_cast<double>(simulations_);
      result.average_depth_hundredths = depth_sum_ * engine::kHundredthsPerDepth / simulations_;
      result.selective_depth = static_cast<int>(selective_depth_);
    }
    const std::uint32_t root = graph_.root;
    const std::uint32_t first = edges_now(root);
    const std::uint32_t end = first == kNoNode ? first : first + edge_count_now(root);
    for (std::uint32_t index = first; index < end; ++index) {
      const PuctEdge& edge = edges_[index];
      const std::uint64_t visits = load(edge.visits);
      if (visits == 0) {
        continue;
      }
      const std::uint32_t child = child_now(edge);
      const auto [child_win_sum, child_count] = child_counts(stats(child));
      const auto child_visits = as_double(std::max<std::uint64_t>(child_count, 1));
      result.root_moves.push_back(RootMove{
          .move = Move{.square = square_from_index(edge.move)},
          .visits = visits,
          .win_rate = (static_cast<double>(child_win_sum) * kInvWinScale) / child_visits,
          .draw_rate = as_double(load(shape(child).draws)) / child_visits,
          .principal_variation = principal_variation(index),
      });
    }
    std::ranges::sort(result.root_moves, RootMove::by_visits);

    if (!result.root_moves.empty()) {
      if (options_.puct_root_choice == PuctRootChoice::kPenalized) {
        // The child's mean can include visits through other parents. Penalize by how often
        // this root tried the move, including visits inherited from an earlier search.
        const auto score = [](const RootMove& move) {
          return move.win_rate - 1.0 / std::sqrt(static_cast<double>(move.visits));
        };
        const auto best = std::ranges::max_element(result.root_moves, {}, score);
        std::rotate(result.root_moves.begin(), best, best + 1);
      }
      result.best_move = result.root_moves.front().move;
      result.principal_variation = result.root_moves.front().principal_variation;
    } else if (first != kNoNode) {
      // The first edge has the highest prior.
      result.best_move = Move{.square = square_from_index(edges_[first].move)};
    } else {
      result.best_move = Move{.square = square_from_index(
                                  std::countr_zero(kBoardMask & ~(root_bits_[0] | root_bits_[1])))};
    }
    return result;
  }

 private:
  struct Path {
    std::array<std::uint32_t, kCellCount + 1> nodes;
    std::array<std::uint32_t, kCellCount> edges;
  };

  // Whether the room between the nodes and the edges holds `edges` more.
  [[nodiscard]] static bool fits(std::uint64_t allocation, std::uint32_t edges) noexcept {
    const auto nodes = static_cast<std::uint32_t>(allocation);
    const auto low = static_cast<std::uint32_t>(allocation >> 32U);
    return low - node_edges(nodes) >= edges;
  }

  // Whether the arena and the table have room for one more node.
  [[nodiscard]] bool fits_node(std::uint64_t allocation) const noexcept {
    const auto nodes = static_cast<std::uint32_t>(allocation);
    return nodes < graph_.layout.node_limit &&
           node_edges(nodes + 1) <= static_cast<std::uint32_t>(allocation >> 32U);
  }

  [[nodiscard]] PuctNodeStats& stats(std::uint32_t node) const noexcept {
    return nodes_[node].stats;
  }
  [[nodiscard]] PuctNodeShape& shape(std::uint32_t node) const noexcept {
    return nodes_[node].shape;
  }
  [[nodiscard]] PuctNodeRecord& record(std::uint32_t node) const noexcept {
    return nodes_[node].record;
  }

  void write_node(std::uint32_t node, const PositionKey& key, int ply) noexcept {
    std::construct_at(
        &nodes_[node],
        PuctNode{.shape = {.ply_value = static_cast<std::uint8_t>(ply)}, .record = {.key = key}});
  }

  void cache_root_shape() noexcept {
    root_first_edge_ = shape(graph_.root).first_edge;
    root_ply_ = shape(graph_.root).ply();
  }

  // Reconciles the root's <= 49 edges with their children after a multi-threaded search or before
  // a pruning, since root edges use a single non-retrying CAS in backup.
  void sync_root_edges() noexcept {
    const std::uint32_t root = graph_.root;
    const std::uint32_t first = shape(root).first_edge;
    if (first == kNoNode) {
      return;
    }
    PuctNodeStats& parent = stats(root);
    const std::uint32_t end = first + shape(root).edge_count();
    for (std::uint32_t index = first; index < end; ++index) {
      PuctEdge& edge = edges_[index];
      if (edge.child == kNoNode) {
        continue;
      }
      const PuctNodeStats& child = stats(edge.child);
      const std::int64_t win_sum = edge_win_sum(edge.visits, child.win_sum, child.visits);
      if (win_sum != edge.win_sum) {
        parent.win_sum += edge.win_sum - win_sum;
        edge.win_sum = win_sum;
      }
    }
  }

  [[nodiscard]] bool has_room(std::uint32_t edges) const noexcept {
    return fits(graph_.allocation, edges) && graph_.node_count() + 1 <= graph_.layout.node_limit;
  }

  // Reserves a full list, including when only its leading moves are stored. The
  // returned index is the actual location only for the threaded search.
  [[nodiscard]] std::uint32_t claim_edges(std::uint32_t count) noexcept {
    const std::uint32_t first = graph_.edge_low() - count;
    graph_.set_allocation(graph_.node_count(), first);
    return first;
  }

  // As claim_edges() among threads, or kNoNode when the room is gone.
  [[nodiscard]] std::uint32_t claim_edges_on_threads(std::uint32_t count) noexcept {
    const std::atomic_ref<std::uint64_t> allocation{graph_.allocation};
    std::uint64_t seen = allocation.load(std::memory_order_relaxed);
    do {
      if (!fits(seen, count)) {
        return kNoNode;
      }
    } while (!allocation.compare_exchange_weak(seen, seen - (std::uint64_t{count} << 32U),
                                               std::memory_order_relaxed));
    return static_cast<std::uint32_t>(seen >> 32U) - count;
  }

  // The place of a new node, or kNoNode when there is no room for one.
  [[nodiscard]] std::uint32_t claim_node() noexcept {
    if (!fits_node(graph_.allocation)) {
      return kNoNode;
    }
    const std::uint32_t node = graph_.node_count();
    graph_.set_allocation(node + 1, graph_.edge_low());
    return node;
  }

  [[nodiscard]] std::uint32_t claim_node_on_threads() noexcept {
    const std::atomic_ref<std::uint64_t> allocation{graph_.allocation};
    std::uint64_t seen = allocation.load(std::memory_order_relaxed);
    do {
      if (!fits_node(seen)) {
        return kNoNode;
      }
    } while (!allocation.compare_exchange_weak(seen, seen + 1, std::memory_order_relaxed));
    return static_cast<std::uint32_t>(seen);
  }

  [[nodiscard]] bool slot_in_use(std::uint64_t slot) const noexcept {
    return (slot >> kSlotGenerationShift) == graph_.generation;
  }

  [[nodiscard]] std::uint64_t slot_for(std::uint64_t hash, std::uint32_t node) const noexcept {
    return (graph_.generation << kSlotGenerationShift) | (slot_tag(hash) << kSlotTagShift) |
           (std::uint64_t{node} + 1U);
  }

  // The node of a position, or kNoNode. Linear probing: a position lies at its hash's slot or after
  // it, before the first slot not in use.
  [[nodiscard]] std::uint32_t find(const PositionKey& key, std::uint64_t hash) const noexcept {
    const std::uint64_t tag = slot_tag(hash);
    for (std::size_t slot = hash & slot_mask_;; slot = (slot + 1) & slot_mask_) {
      const std::uint64_t entry = slots_[slot];
      if (!slot_in_use(entry)) {
        return kNoNode;
      }
      if (((entry >> kSlotTagShift) & kSlotTagMask) == tag && record(slot_node(entry)).key == key) {
        return slot_node(entry);
      }
    }
  }

  void insert(std::uint64_t hash, std::uint32_t node) noexcept {
    std::size_t slot = hash & slot_mask_;
    while (slot_in_use(slots_[slot])) {
      slot = (slot + 1) & slot_mask_;
    }
    slots_[slot] = slot_for(hash, node);
  }

  // A slot, once in use, keeps its node until the table is emptied, which no thread sees: so a
  // thread that inserts a position probes past every slot another thread filled with it.
  [[nodiscard]] std::uint32_t find_on_threads(const PositionKey& key,
                                              std::uint64_t hash) const noexcept {
    const std::uint64_t tag = slot_tag(hash);
    for (std::size_t slot = hash & slot_mask_;; slot = (slot + 1) & slot_mask_) {
      const std::uint64_t entry =
          std::atomic_ref<std::uint64_t>{slots_[slot]}.load(std::memory_order_acquire);
      if (!slot_in_use(entry)) {
        return kNoNode;
      }
      if (((entry >> kSlotTagShift) & kSlotTagMask) == tag && record(slot_node(entry)).key == key) {
        return slot_node(entry);
      }
    }
  }

  // Inserts a node unless another thread has inserted its position, and returns the node in the
  // table. The node is written before its slot is published, with release.
  [[nodiscard]] std::uint32_t insert_on_threads(const PositionKey& key, std::uint64_t hash,
                                                std::uint32_t node) noexcept {
    const std::uint64_t entry = slot_for(hash, node);
    const std::uint64_t tag = slot_tag(hash);
    for (std::size_t slot = hash & slot_mask_;; slot = (slot + 1) & slot_mask_) {
      const std::atomic_ref<std::uint64_t> cell{slots_[slot]};
      std::uint64_t seen = cell.load(std::memory_order_acquire);
      if (!slot_in_use(seen) && cell.compare_exchange_strong(seen, entry, std::memory_order_release,
                                                             std::memory_order_acquire)) {
        return node;
      }
      if (((seen >> kSlotTagShift) & kSlotTagMask) == tag && record(slot_node(seen)).key == key) {
        return slot_node(seen);
      }
    }
  }

  // Empties the table, by moving to its next generation, and inserts every node. Prefetches eight
  // slots ahead to hide L3/DRAM misses across the table.
  void rebuild_table() {
    next_generation();
    const std::uint32_t count = graph_.node_count();
    constexpr std::uint32_t kPrefetch = 8;
    std::array<std::uint64_t, kPrefetch> hashes{};
    const std::uint32_t prime = std::min(count, kPrefetch);
    for (std::uint32_t i = 0; i < prime; ++i) {
      hashes[i] = key_hash(record(i).key);
      __builtin_prefetch(&slots_[hashes[i] & slot_mask_], 1, 1);
    }
    for (std::uint32_t node = 0; node < count; ++node) {
      const std::uint64_t hash = hashes[node & (kPrefetch - 1)];
      if (node + kPrefetch < count) {
        const std::uint64_t next_hash = key_hash(record(node + kPrefetch).key);
        hashes[node & (kPrefetch - 1)] = next_hash;
        __builtin_prefetch(&slots_[next_hash & slot_mask_], 1, 1);
      }
      insert(hash, node);
    }
  }

  void next_generation() noexcept {
    if (graph_.generation == kLastGeneration) {
      std::fill_n(slots_, graph_.layout.slots, 0);
      graph_.generation = 0;
    }
    ++graph_.generation;
  }

  void start_graph(const PositionKey& key, int ply) {
    graph_.set_allocation(0, graph_.edge_capacity);
    graph_.packed_low = options_.threads == 1 ? graph_.edge_capacity : 0;
    next_generation();
    graph_.root = claim_node();
    write_node(graph_.root, key, ply);
    insert(key_hash(key), graph_.root);
  }

  // Each edge slice's header edge keeps a 49-bit mask in `visits` naming the edges whose `shared`
  // state is non-zero, so one-thread selection checks only those edges.
  void set_sync_bit(std::uint32_t edge_index) noexcept {
    const std::uint32_t off = edges_[edge_index].header_offset;
    PuctEdge& header = edges_[edge_index + off];
    const std::uint32_t rel = static_cast<std::uint32_t>(header.move) - off;
    header.visits |= std::uint64_t{1} << rel;
  }

  void clear_sync_bit(std::uint32_t edge_index) noexcept {
    const std::uint32_t off = edges_[edge_index].header_offset;
    PuctEdge& header = edges_[edge_index + off];
    const std::uint32_t rel = static_cast<std::uint32_t>(header.move) - off;
    header.visits &= ~(std::uint64_t{1} << rel);
  }

  void set_sync_bit_on_threads(std::uint32_t edge_index) noexcept {
    const std::uint32_t off = edges_[edge_index].header_offset;
    PuctEdge& header = edges_[edge_index + off];
    const std::uint32_t rel = static_cast<std::uint32_t>(header.move) - off;
    std::atomic_ref<std::uint64_t>{header.visits}.fetch_or(std::uint64_t{1} << rel,
                                                           std::memory_order_relaxed);
  }

  // The child of the move a simulation takes first: the position's node if the graph has one,
  // which makes the move a transposition, or a new node. kNoNode when there is no room for one.
  [[nodiscard]] std::uint32_t link(std::uint32_t edge_index, std::uint32_t parent,
                                   const PositionKey& key, int ply) {
    const std::uint64_t hash = key_hash(key);
    std::uint32_t child = find(key, hash);
    if (child == kNoNode) {
      child = claim_node();
      if (child == kNoNode) {
        return kNoNode;
      }
      write_node(child, key, ply);
      insert(hash, child);
    }
    edges_[edge_index].child = child;
    ++shape(parent).children;
    PuctNodeRecord& node = record(child);
    const std::uint32_t parents = node.parent_count();
    if (parents == 0) {
      node.parents = (std::uint64_t{edge_index} << PuctNodeRecord::kFirstParentShift) | 1U;
      return child;
    }
    if (parents == 1) {
      shape(child).second_parent = edge_index;
      edges_[node.first_parent()].shared = 1;
      set_sync_bit(node.first_parent());
      shape(child).flags |= PuctNodeShape::kDirty0Bit;
      edges_[edge_index].shared = 0;
    } else if (parents == 2) {
      edges_[node.first_parent()].shared = 2;
      set_sync_bit(node.first_parent());
      edges_[shape(child).second_parent].shared = 2;
      set_sync_bit(shape(child).second_parent);
      edges_[edge_index].shared = 2;
      set_sync_bit(edge_index);
    } else {
      edges_[edge_index].shared = 2;
      set_sync_bit(edge_index);
    }
    ++node.parents;
    return child;
  }

  // As link(), among threads. Two threads that reach a new position at once may both write a node
  // for it, and the one whose node the table does not take leaves it unused, without parents, for
  // the next pruning to remove. Shared edges are marked 2 (and their header sync bits set) so a
  // later one-thread search reusing the same root stays sound.
  [[nodiscard]] std::uint32_t link_on_threads(std::uint32_t edge_index, std::uint32_t parent,
                                              const PositionKey& key, int ply) {
    const std::uint64_t hash = key_hash(key);
    std::uint32_t child = find_on_threads(key, hash);
    if (child == kNoNode) {
      const std::uint32_t claimed = claim_node_on_threads();
      if (claimed == kNoNode) {
        full_.store(true, std::memory_order_relaxed);
        return kNoNode;
      }
      write_node(claimed, key, ply);
      child = insert_on_threads(key, hash, claimed);
    }
    std::uint32_t linked = kNoNode;
    if (!std::atomic_ref<std::uint32_t>{edges_[edge_index].child}.compare_exchange_strong(
            linked, child, std::memory_order_acq_rel, std::memory_order_acquire)) {
      return linked;
    }
    std::atomic_ref<std::uint8_t>{shape(parent).children}.fetch_add(1, std::memory_order_relaxed);
    const std::atomic_ref<std::uint64_t> parents{record(child).parents};
    std::uint64_t seen = parents.load(std::memory_order_relaxed);
    std::uint64_t count = 0;
    do {
      count = seen & PuctNodeRecord::kParentCountMask;
    } while (!parents.compare_exchange_weak(
        seen,
        count == 0 ? (std::uint64_t{edge_index} << PuctNodeRecord::kFirstParentShift) | 1U
                   : seen + 1,
        std::memory_order_relaxed));
    if (count == 1) {
      const auto first_parent =
          static_cast<std::uint32_t>(seen >> PuctNodeRecord::kFirstParentShift);
      std::atomic_ref<std::uint8_t>{edges_[first_parent].shared}.store(2,
                                                                       std::memory_order_relaxed);
      set_sync_bit_on_threads(first_parent);
    }
    if (count >= 1) {
      std::atomic_ref<std::uint8_t>{edges_[edge_index].shared}.store(2, std::memory_order_relaxed);
      set_sync_bit_on_threads(edge_index);
    }
    return child;
  }

  // A finished game by its result, any other position by the net's value. The first time a
  // position is reached, its edges are added with the net's priors, if the arena has room for all
  // of them; a position whose edges did not fit is judged again by the net each time.
  [[nodiscard]] Judgement judge_and_expand(std::uint32_t node, const std::array<Bitboard, 2>& bits,
                                           int mover, int ply) {
    const auto count = static_cast<std::uint32_t>(kCellCount - ply);
    const bool expand = fits(graph_.allocation, count + 1);
    LeafEvaluation eval;
    net_.evaluate_leaf(bits[0], bits[1], player_of(mover), ply, handicap_half_points_, expand, eval,
                       options_.policy_temperature);
    if (expand) {
      static_cast<void>(claim_edges(count + 1));
      if (node == graph_.root || count <= kPrefix || !add_compact(node, eval)) {
        graph_.packed_low -= count + 1;
        const auto first = graph_.packed_low;
        add_edges_unsorted(node, eval, first);
        shape(node).first_edge = first;
      }
    }
    return judge_by_value(eval.value_logit, player_of(mover));
  }

  // As judge_and_expand(), among threads: of the threads that reach a node before its edges are
  // published, the first adds them, and the others judge it by the net alone.
  [[nodiscard]] Judgement judge_and_expand_on_threads(std::uint32_t node,
                                                      const std::array<Bitboard, 2>& bits,
                                                      int mover, int ply, bool may_expand) {
    const std::atomic_ref<std::uint32_t> first_edge{shape(node).first_edge};
    std::uint32_t unexpanded = kNoNode;
    std::uint32_t first = kNoNode;
    if (may_expand &&
        first_edge.compare_exchange_strong(unexpanded, kAddingEdges, std::memory_order_relaxed)) {
      first = claim_edges_on_threads(static_cast<std::uint32_t>(kCellCount - ply) + 1);
      if (first == kNoNode) {
        first_edge.store(kNoNode, std::memory_order_relaxed);
        full_.store(true, std::memory_order_relaxed);
      }
    }
    LeafEvaluation eval;
    net_.evaluate_leaf(bits[0], bits[1], player_of(mover), ply, handicap_half_points_,
                       first != kNoNode, eval, options_.policy_temperature);
    if (first != kNoNode) {
      add_edges_unsorted(node, eval, first);
      first_edge.store(first, std::memory_order_release);
    }
    return judge_by_value(eval.value_logit, player_of(mover));
  }

  [[nodiscard]] Judgement judge_finished(const std::array<Bitboard, 2>& bits) const noexcept {
    const Score margin =
        (2 * (score_of_pieces(bits[0]) - score_of_pieces(bits[1]))) - handicap_half_points_;
    return Judgement{.player_one_win = win_value(margin), .draw = margin == 0};
  }

  // A position whose move found no room in the graph, judged by the net again.
  [[nodiscard]] Judgement judge_by_net(const std::array<Bitboard, 2>& bits, int mover, int ply) {
    LeafEvaluation eval;
    net_.evaluate_leaf(bits[0], bits[1], player_of(mover), ply, handicap_half_points_, false, eval);
    return judge_by_value(eval.value_logit, player_of(mover));
  }

  [[nodiscard]] static Judgement judge_by_value(std::int32_t value_logit,
                                                Player side_to_move) noexcept {
    const double chance = value_win_chance(value_logit);
    return Judgement{.player_one_win = side_to_move == Player::kOne ? chance : 1.0 - chance};
  }

  // A compact list ends in an unvisited move for which selection can stop. Its
  // predecessors use exactly the same order and prior bits as the full list.
  [[nodiscard]] bool add_compact(std::uint32_t node, const LeafEvaluation& eval) {
    std::array<std::uint64_t, kPrefix> leading{};
    for (std::uint32_t j = 0; j < eval.move_count; ++j) {
      auto carry = move_key(eval.priors[j], eval.moves[j]);
      for (auto& slot : leading) {
        const auto previous = slot;
        slot = std::max(previous, carry);
        carry = std::min(previous, carry);
      }
    }
    if (options_.puct * key_prior(leading.back()) <= kStrictPriorMargin) {
      return false;
    }
    graph_.packed_low -= kPrefix + 1;
    const auto first = graph_.packed_low;
    write_sorted_edges(node, first, leading);
    // In a header, the offset counts omitted moves for the next compaction.
    edges_[first + kPrefix].header_offset = static_cast<std::uint8_t>(eval.move_count - kPrefix);
    shape(node).flags |= kCompact | PuctNodeShape::kSortedBit;
    shape(node).first_edge = first;
    return true;
  }

  void move_parent(std::uint32_t child, std::uint32_t from, std::uint32_t to) noexcept {
    if (child == kNoNode) {
      return;
    }
    auto& target = record(child);
    if (target.first_parent() == from) {
      target.parents =
          target.parent_count() | (std::uint64_t{to} << PuctNodeRecord::kFirstParentShift);
    } else if (target.parent_count() >= 2 && shape(child).second_parent == from) {
      shape(child).second_parent = to;
    }
  }

  // Each expansion abandons a prefix. If that would push physical space over the
  // full-list charge, pack only the live lists, omitting the prefix being replaced.
  // Node indices, search state, edge order within a list and sync bits all survive.
  [[gnu::noinline]] void sweep_lists(Path& path, std::size_t depth, std::uint32_t omit) {
    // A shared child's other parent can move into the very slot we are vacating.
    // Detach the saved prefix until it has a new address.
    for (std::uint32_t j = 0; j < kPrefix; ++j) {
      move_parent(edges_[omit + j].child, omit + j, kNoNode);
    }
    for (std::size_t i = 0; i < depth; ++i) {
      path.edges[i] -= shape(path.nodes[i]).first_edge;
    }
    std::uint32_t low = graph_.edge_capacity;
    for (auto top = low; top > graph_.packed_low;) {
      const auto header = edges_[top - 1];
      const auto length = static_cast<std::uint32_t>(header.move) + 1;
      top -= length;
      if (header.shared == kObsolete || top == omit) {
        continue;
      }
      low -= length;
      if (low != top) {
        std::memmove(static_cast<void*>(&edges_[low]), &edges_[top], length * sizeof(PuctEdge));
        shape(header.child).first_edge = low;
        for (std::uint32_t j = 0; j < header.move; ++j) {
          move_parent(edges_[low + j].child, top + j, low + j);
        }
      }
    }
    for (std::size_t i = 0; i < depth; ++i) {
      path.edges[i] += shape(path.nodes[i]).first_edge;
    }
    graph_.packed_low = low;
  }

  // Recreate the remaining priors before taking the final stored move. Its selection
  // has not changed the path yet, so moving this list cannot invalidate an earlier
  // edge on the path. A pointer to the list may also be held by a shared child.
  [[gnu::noinline]] std::uint32_t materialize(std::uint32_t node,
                                              const std::array<Bitboard, 2>& bits, int mover,
                                              int ply, Path& path, std::size_t depth) {
    auto& owner = shape(node);
    const auto old = owner.first_edge;
    const auto count = owner.edge_count();
    LeafEvaluation eval;
    net_.evaluate_leaf(bits[0], bits[1], player_of(mover), ply, handicap_half_points_, true, eval,
                       options_.policy_temperature);
    const bool sweep = graph_.packed_low - graph_.edge_low() < count + 1;
    std::array<PuctEdge, kPrefix + 1> saved;
    const PuctEdge* prefix = &edges_[old];
    if (sweep) [[unlikely]] {
      std::copy_n(prefix, saved.size(), saved.begin());
      prefix = saved.data();
      sweep_lists(path, depth, old);
    } else {
      edges_[old + kPrefix].shared = kObsolete;
    }
    assert(graph_.packed_low - graph_.edge_low() >= count + 1);
    graph_.packed_low -= count + 1;
    const auto first = graph_.packed_low;
    add_edges_sorted(node, eval, first);
    for (std::uint32_t j = 0; j < kPrefix; ++j) {
      auto& edge = edges_[first + j];
      assert(edge.move == prefix[j].move && edge.prior == prefix[j].prior);
      edge = prefix[j];
      edge.header_offset = static_cast<std::uint8_t>(count - j);
      move_parent(edge.child, sweep ? kNoNode : old + j, first + j);
    }
    edges_[first + count].visits = prefix[kPrefix].visits;
    owner.flags &= ~kCompact;
    owner.first_edge = first;
    if (sweep) {
      best_edge_ = most_visited_edge(graph_.root);
    } else if (node == graph_.root && best_edge_ != kNoNode) {
      best_edge_ = first + (best_edge_ - old);
    }
    return first + kPrefix - 1;
  }

  // Writes a position's edges from `first`, in the order of the net's moves, then their header,
  // and swaps the highest-prior edge (the lower square on a tie) to the front. The others are
  // sorted when the node is next selected.
  void add_edges_unsorted(std::uint32_t node, const LeafEvaluation& eval, std::uint32_t first) {
    const auto count = static_cast<std::uint32_t>(eval.move_count);
    std::uint32_t best = first;
    float best_prior = -1.0F;
    for (std::uint32_t index = 0; index < count; ++index) {
      const float prior = eval.priors[index];
      std::construct_at(&edges_[first + index],
                        PuctEdge{.prior = prior,
                                 .move = eval.moves[index],
                                 .header_offset = static_cast<std::uint8_t>(count - index)});
      if (prior > best_prior) {
        best_prior = prior;
        best = first + index;
      }
    }
    write_header(node, first, count);
    if (best != first) {
      std::swap(edges_[first], edges_[best]);
      edges_[first].header_offset = static_cast<std::uint8_t>(count);
      edges_[best].header_offset = static_cast<std::uint8_t>(first + count - best);
    }
  }

  // Writes a position's edges from `first` in order of descending prior and ascending square.
  void add_edges_sorted(std::uint32_t node, const LeafEvaluation& eval, std::uint32_t first) {
    const auto count = static_cast<std::uint32_t>(eval.move_count);
    std::array<std::uint64_t, kCellCount> ordered;
    for (std::uint32_t index = 0; index < count; ++index) {
      ordered[index] = move_key(eval.priors[index], eval.moves[index]);
    }
    std::sort(ordered.begin(), ordered.begin() + count, std::greater<>{});
    write_sorted_edges(node, first, std::span{ordered}.first(count));
  }

  void write_sorted_edges(std::uint32_t node, std::uint32_t first,
                          std::span<const std::uint64_t> ordered) noexcept {
    const auto count = static_cast<std::uint32_t>(ordered.size());
    for (std::uint32_t index = 0; index < count; ++index) {
      std::construct_at(&edges_[first + index],
                        PuctEdge{.prior = key_prior(ordered[index]),
                                 .move = key_move(ordered[index]),
                                 .header_offset = static_cast<std::uint8_t>(count - index)});
    }
    write_header(node, first, count);
  }

  void write_header(std::uint32_t node, std::uint32_t first, std::uint32_t count) noexcept {
    std::construct_at(&edges_[first + count],
                      PuctEdge{.child = node, .move = static_cast<std::uint8_t>(count)});
  }

  // Sorts the unvisited edges [start, end) by descending prior and ascending square.
  void sort_unvisited_tail(std::uint32_t start, std::uint32_t end) noexcept {
    const std::uint32_t count = end - start;
    if (count <= 1) {
      return;
    }
    std::array<std::uint64_t, kCellCount> keys;
    for (std::uint32_t index = 0; index < count; ++index) {
      const PuctEdge& edge = edges_[start + index];
      keys[index] = move_key(edge.prior, edge.move);
    }
    std::sort(keys.begin(), keys.begin() + count, std::greater<>{});
    for (std::uint32_t index = 0; index < count; ++index) {
      PuctEdge& edge = edges_[start + index];
      edge.prior = key_prior(keys[index]);
      edge.move = key_move(keys[index]);
    }
  }

  // A shared edge's child may have gained visits through its other parents since the edge last
  // read it: its win sum and its parent's are brought up to date before a selection reads them.
  [[gnu::noinline]] void sync(PuctNodeStats& parent, std::uint32_t edge_index) noexcept {
    PuctEdge& edge = edges_[edge_index];
    const std::uint32_t child_index = edge.child;
    const PuctNodeStats& child = stats(child_index);
    const std::uint64_t child_visits = child.visits;
    if (edge.shared == 1) {
      edge.shared = 0;
      clear_sync_bit(edge_index);
      const PuctNodeRecord& child_record = record(child_index);
      if (child_record.parent_count() == 2) {
        if (edge_index == child_record.first_parent()) {
          shape(child_index).flags &= ~PuctNodeShape::kDirty0Bit;
        } else {
          shape(child_index).flags &= ~PuctNodeShape::kDirty1Bit;
        }
      }
    }
    if (child_visits == edge.synced_visits) [[likely]] {
      return;
    }
    edge.synced_visits = static_cast<std::uint32_t>(child_visits);
    const std::int64_t win_sum = edge_win_sum(edge.visits, child.win_sum, child_visits);
    if (win_sum != edge.win_sum) {
      parent.win_sum += edge.win_sum - win_sum;
      edge.win_sum = win_sum;
    }
  }

  // As sync(), among threads. One try is enough: a selection only reads, and the simulations that
  // change the child bring the edge up to date as they finish.
  void sync_on_threads(PuctNodeStats& parent, PuctEdge& edge) noexcept {
    const std::uint32_t child_index = child_now(edge);
    if (child_index == kNoNode) {
      return;
    }
    const PuctNodeStats& child = stats(child_index);
    const std::uint64_t cv_quick = load(child.visits);
    if (cv_quick == 0 || cv_quick == load(edge.synced_visits)) [[likely]] {
      return;
    }
    const std::uint64_t visits = load(edge.visits);
    if (visits == 0) {
      return;
    }
    const auto [child_win_sum, child_visits] = child_counts(child);
    if (child_visits == 0) {
      return;
    }
    const std::int64_t win_sum = edge_win_sum(visits, child_win_sum, child_visits);
    const std::atomic_ref<std::int64_t> edge_win{edge.win_sum};
    std::int64_t seen = edge_win.load(std::memory_order_relaxed);
    if (seen != win_sum &&
        edge_win.compare_exchange_strong(seen, win_sum, std::memory_order_relaxed)) {
      std::atomic_ref<std::int64_t>{parent.win_sum}.fetch_add(seen - win_sum,
                                                              std::memory_order_release);
    }
    std::atomic_ref<std::uint32_t>{edge.synced_visits}.store(
        static_cast<std::uint32_t>(child_visits), std::memory_order_relaxed);
  }

  // A node with edges has been visited at least once: by the simulation that added them. On the
  // first selection after that, every edge is unvisited and the first has the highest prior; when
  // `puct * prior > kStrictPriorMargin`, it is returned at once. On the second, the edges after it
  // are sorted once, by descending prior and ascending square. When all visited moves come first,
  // selection stops at the first unvisited edge that passes the same margin.
  [[nodiscard]] std::uint32_t select_edge(std::uint32_t parent_index) noexcept {
    PuctNodeShape& node = shape(parent_index);
    PuctNodeStats& parent = stats(parent_index);
    const std::uint32_t first = node.first_edge;
    const std::uint32_t end = first + stored_edge_count(node);
    if (!node.sorted()) {
      const PuctEdge& first_edge = edges_[first];
      if (options_.puct * static_cast<double>(first_edge.prior) > kStrictPriorMargin) [[likely]] {
        if (first_edge.visits == 0) {
          return first;
        }
        sort_unvisited_tail(first + 1, end);
        node.flags |= PuctNodeShape::kSortedBit;
      }
    }
    std::uint64_t sync_mask = edges_[end].visits;
    while (sync_mask != 0) [[unlikely]] {
      const std::uint32_t rel = static_cast<std::uint32_t>(std::countr_zero(sync_mask));
      sync_mask &= sync_mask - 1;
      const std::uint32_t edge_index = first + rel;
      const PuctEdge& edge = edges_[edge_index];
      if (edge.shared == 1 || stats(edge.child).visits != edge.synced_visits) [[unlikely]] {
        sync(parent, edge_index);
      }
    }
    const double parent_visits = as_double(parent.visits);
    const double exploration = options_.puct * std::sqrt(parent_visits) * kWinScaleDouble;
    const auto first_play = [this, &parent, parent_visits] {
      return ((1.0 - options_.first_play_reduction) * kWinScaleDouble) -
             (static_cast<double>(parent.win_sum) / parent_visits);
    };
    // Exploration can visit moves out of order. A gap can hide a visited move
    // beyond the first unvisited one, even when the list is sorted.
    if (!node.sorted() || node.children != node.visited_prefix) [[unlikely]] {
      return scan_all(first, end, exploration, first_play());
    }
    return choose_edge<false, true>(
        edges_, first, first + node.visited_prefix, end, options_.puct, exploration, true,
        [](std::uint32_t) {}, first_play);
  }

  // With no early stop, keep the per-edge loop free of the test for a safe prior.
  [[nodiscard, gnu::noinline]] std::uint32_t scan_all(std::uint32_t first, std::uint32_t end,
                                                      double exploration,
                                                      double first_play) const noexcept {
    return choose_edge<false, false>(
        edges_, first, first, end, options_.puct, exploration, false, [](std::uint32_t) {},
        [first_play] { return first_play; });
  }

  // As select_edge() at the root of a new graph, whose edges no other node shares, with the priors,
  // forced playouts, and first-play reduction of explore_root(). Scans every edge with
  // select_edge()'s values, so that an exploration that changes nothing selects as select_edge()
  // does.
  [[nodiscard]] std::uint32_t select_explored_root_edge() noexcept {
    PuctNodeShape& node = shape(graph_.root);
    const PuctNodeStats& parent = stats(graph_.root);
    const std::uint32_t first = node.first_edge;
    const std::uint32_t end = first + node.edge_count();
    if (!explored_priors_ready_) {
      // Exploration can visit any move first. Put the tail in its final order before
      // linking a child, so a later ordinary search never sorts a visited edge.
      sort_unvisited_tail(first + 1, end);
      node.flags |= PuctNodeShape::kSortedBit;
      const double weight = exploration_->noise_weight;
      for (std::uint32_t index = first; index < end; ++index) {
        const PuctEdge& edge = edges_[index];
        explored_priors_[edge.move] = ((1.0 - weight) * static_cast<double>(edge.prior)) +
                                      (weight * exploration_->noise[edge.move]);
      }
      explored_priors_ready_ = true;
    }
    const double parent_visits = as_double(parent.visits);
    const double exploration = options_.puct * std::sqrt(parent_visits) * kWinScaleDouble;
    const double first_play = ((1.0 - exploration_->first_play_reduction) * kWinScaleDouble) -
                              (static_cast<double>(parent.win_sum) / parent_visits);
    // The root's own evaluation is one of its visits.
    const double forcing = exploration_->forced_playouts * as_double(parent.visits - 1);
    std::uint32_t best = first;
    int best_move = kCellCount;
    double best_value = -std::numeric_limits<double>::infinity();
    for (std::uint32_t index = first; index < end; ++index) {
      const PuctEdge& edge = edges_[index];
      const double prior = explored_priors_[edge.move];
      const double count = as_double(edge.visits);
      double value = 0.0;
      if (forcing > 0.0 && prior > 0.0 && count < std::floor(std::sqrt(forcing * prior))) {
        value = std::numeric_limits<double>::infinity();
      } else if (edge.visits == 0) {
        value = first_play + (exploration * prior);
      } else {
        value = (static_cast<double>(edge.win_sum) / count) + (exploration * prior / (1.0 + count));
      }
      if (value > best_value || (value == best_value && edge.move < best_move)) {
        best = index;
        best_value = value;
        best_move = edge.move;
      }
    }
    return best;
  }

  // As select_edge(), with the simulations in flight on each edge counted as losses until they
  // finish. kNoNode while another thread sorts the edges, when the caller judges the node as a
  // leaf. An edge's prior and move never change once its place is final: the first edge's from the
  // start, the others' once they are sorted.
  [[nodiscard]] std::uint32_t select_edge_on_threads(std::uint32_t parent_index,
                                                     std::uint32_t first, int ply) {
    PuctNodeShape& node = shape(parent_index);
    PuctNodeStats& parent = stats(parent_index);
    const std::uint32_t end = first + static_cast<std::uint32_t>(kCellCount - ply);
    bool sorted = (std::atomic_ref<std::uint8_t>{node.flags}.load(std::memory_order_acquire) &
                   PuctNodeShape::kSortedBit) != 0;
    if (!sorted) {
      const PuctEdge& first_edge = edges_[first];
      if (options_.puct * static_cast<double>(first_edge.prior) > kStrictPriorMargin) [[likely]] {
        if (load(first_edge.visits) == 0) {
          return first;
        }
        if (!sort_on_threads(node, first, end)) {
          return kNoNode;
        }
        sorted = true;
      }
    }
    // A node's edges are published before the simulation that added them finishes there.
    const double parent_visits = as_double(std::max<std::uint64_t>(load(parent.visits), 1));
    const double exploration = options_.puct * std::sqrt(parent_visits) * kWinScaleDouble;
    return choose_edge<true, true>(
        edges_, first, end, end, options_.puct, exploration, sorted,
        [this, &parent](std::uint32_t index) { sync_on_threads(parent, edges_[index]); },
        [this, &parent, parent_visits] {
          return ((1.0 - options_.first_play_reduction) * kWinScaleDouble) -
                 (static_cast<double>(load(parent.win_sum)) / parent_visits);
        });
  }

  // Sorts a node's edges after the first, as select_edge() does, unless another thread has, and
  // returns true, or false while another thread sorts them. The first edge of a node that is not
  // sorted passes the margin, so no thread selects or reads the others while they are unsorted, and
  // they are all unvisited; while the node is marked as having its edges added, no thread reaches
  // them.
  bool sort_on_threads(PuctNodeShape& parent, std::uint32_t first, std::uint32_t end) noexcept {
    const std::atomic_ref<std::uint32_t> first_edge{parent.first_edge};
    std::uint32_t seen = first;
    if (!first_edge.compare_exchange_strong(seen, kAddingEdges, std::memory_order_acquire,
                                            std::memory_order_relaxed)) {
      return false;
    }
    const std::atomic_ref<std::uint8_t> flags{parent.flags};
    if ((flags.load(std::memory_order_relaxed) & PuctNodeShape::kSortedBit) == 0) {
      sort_unvisited_tail(first + 1, end);
      flags.fetch_or(PuctNodeShape::kSortedBit, std::memory_order_release);
    }
    first_edge.store(first, std::memory_order_release);
    return true;
  }

  // Adds the simulation's result to the node where it left the graph, as one of the node's own
  // evaluations, then to each edge and node above it: an edge's win sum becomes its visits times
  // its child's mean, and its parent's win sum changes by the visit less what the win sum gained.
  void back_up(const Path& path, std::size_t depth, const Judgement& judgement) noexcept {
    // The player who made the move into the node at `depth`.
    const int into = root_mover_ ^ static_cast<int>((depth + 1) % 2);
    const std::uint32_t leaf = path.nodes[depth];
    const std::int64_t value =
        scale_win(into == 0 ? judgement.player_one_win : 1.0 - judgement.player_one_win);
    const std::uint32_t draw = judgement.draw ? 1U : 0U;
    // Every move adds a stone, so a path never meets a node twice, and the child's new counts can
    // be carried from one level to the next.
    PuctNodeStats& leaf_stats = stats(leaf);
    std::uint64_t child_visits = ++leaf_stats.visits;
    std::int64_t child_win_sum = leaf_stats.win_sum += value;
    record(leaf).base_win_sum += value;
    shape(leaf).draws += draw;
    for (std::size_t level = depth; level-- > 0;) {
      const std::uint32_t edge_index = path.edges[level];
      PuctEdge& edge = edges_[edge_index];
      const std::uint32_t child = path.nodes[level + 1];
      const std::uint32_t parent = path.nodes[level];
      PuctNodeStats& parent_stats = stats(parent);
      const std::uint64_t edge_visits = ++edge.visits;
      if (edge_visits == 1) [[unlikely]] {
        PuctNodeShape& ps = shape(parent);
        if (edge_index == ps.first_edge + ps.visited_prefix) {
          const std::uint32_t edge_count = stored_edge_count(ps);
          std::uint32_t vp = ps.visited_prefix + 1;
          while (vp < edge_count && edges_[ps.first_edge + vp].visits != 0) {
            ++vp;
          }
          ps.visited_prefix = static_cast<std::uint8_t>(vp);
        }
      }
      const std::int64_t win_sum =
          edge_visits == child_visits
              ? child_win_sum
              : shared_edge_win_sum(edge_visits, child_win_sum, child_visits);
      edge.synced_visits = static_cast<std::uint32_t>(child_visits);
      const PuctNodeRecord& child_record = record(child);
      if (child_record.parent_count() == 2) {
        PuctNodeShape& cs = shape(child);
        if (edge_index == child_record.first_parent()) {
          if (edge.shared == 1) {
            edge.shared = 0;
            clear_sync_bit(edge_index);
            cs.flags &= ~PuctNodeShape::kDirty0Bit;
          }
          if ((cs.flags & PuctNodeShape::kDirty1Bit) == 0) {
            cs.flags |= PuctNodeShape::kDirty1Bit;
            edges_[cs.second_parent].shared = 1;
            set_sync_bit(cs.second_parent);
          }
        } else {
          if (edge.shared == 1) {
            edge.shared = 0;
            clear_sync_bit(edge_index);
            cs.flags &= ~PuctNodeShape::kDirty1Bit;
          }
          if ((cs.flags & PuctNodeShape::kDirty0Bit) == 0) {
            cs.flags |= PuctNodeShape::kDirty0Bit;
            edges_[child_record.first_parent()].shared = 1;
            set_sync_bit(child_record.first_parent());
          }
        }
      } else if (edge.shared == 1) {
        edge.shared = 0;
        clear_sync_bit(edge_index);
      }
      child_win_sum = parent_stats.win_sum += (kWinScale + edge.win_sum) - win_sum;
      child_visits = ++parent_stats.visits;
      edge.win_sum = win_sum;
      shape(parent).draws += draw;
    }
  }

  // As back_up(), among threads. Visits were already added on the way down (virtual loss), so
  // backup updates only win sums: atomic additions on nodes (carried up in registers for root and
  // shared edges via acq_rel) and a compare-and-swap on each edge (single try on shared and root
  // edges; retrying on non-root unshared edges until the edge holds what its child holds).
  // Conservation holds exactly across every update.
  void back_up_on_threads(const Path& path, std::size_t depth,
                          const Judgement& judgement) noexcept {
    const int into = root_mover_ ^ static_cast<int>((depth + 1) % 2);
    const std::uint32_t leaf = path.nodes[depth];
    const std::int64_t value =
        scale_win(into == 0 ? judgement.player_one_win : 1.0 - judgement.player_one_win);
    std::atomic_ref<std::int64_t>{record(leaf).base_win_sum}.fetch_add(value,
                                                                       std::memory_order_relaxed);
    std::int64_t child_win = std::atomic_ref<std::int64_t>{stats(leaf).win_sum}.fetch_add(
                                 value, std::memory_order_acq_rel) +
                             value;
    if (judgement.draw) {
      std::atomic_ref<std::uint32_t>{shape(leaf).draws}.fetch_add(1U, std::memory_order_relaxed);
    }
    for (std::size_t level = depth; level-- > 0;) {
      PuctEdge& edge = edges_[path.edges[level]];
      const PuctNodeStats& child = stats(path.nodes[level + 1]);
      PuctNodeStats& parent = stats(path.nodes[level]);
      std::int64_t gain = kWinScale;
      const std::atomic_ref<std::int64_t> edge_win{edge.win_sum};
      if (level == 0) {
        // Root edges have at most one parent (the root); a single try avoids root CAS spin, and
        // sync_root_edges() reconciles the <= 49 root edges before pruning and at search end.
        std::int64_t seen = edge_win.load(std::memory_order_relaxed);
        if (child_win != seen &&
            edge_win.compare_exchange_strong(seen, child_win, std::memory_order_relaxed)) {
          gain += seen - child_win;
        }
      } else if (load(edge.shared) != 0) {
        // Shared edge: single try using carried child_win; conservation holds even on CAS failure.
        std::int64_t seen = edge_win.load(std::memory_order_relaxed);
        const std::uint64_t cv = load(child.visits);
        const std::uint64_t e_visits = load(edge.visits);
        const std::int64_t win_sum =
            e_visits == cv ? child_win : shared_edge_win_sum(e_visits, child_win, cv);
        if (win_sum != seen &&
            edge_win.compare_exchange_strong(seen, win_sum, std::memory_order_relaxed)) {
          gain += seen - win_sum;
          std::atomic_ref<std::uint32_t>{edge.synced_visits}.store(static_cast<std::uint32_t>(cv),
                                                                   std::memory_order_relaxed);
        }
      } else {
        // Unshared non-root edge: load edge.win_sum before child_counts so no thread overwrites
        // the edge with a child win sum older than the one already stored. That alone leaves a
        // gap: a thread that changes the child after this thread's read may find the edge already
        // equal to the child's new sum (a dip and a recovery give the old sum back) and not write
        // it, and this thread's compare-and-swap then stores the dip. So a thread that wrote the
        // edge reads the child again, and writes again until what it wrote is still the child's.
        while (true) {
          std::int64_t seen = edge_win.load(std::memory_order_acquire);
          const auto [cw, cv] = child_counts(child);
          const std::uint64_t e_visits = load(edge.visits);
          const std::int64_t win_sum = e_visits == cv ? cw : shared_edge_win_sum(e_visits, cw, cv);
          if (win_sum == seen) {
            break;
          }
          if (edge_win.compare_exchange_weak(seen, win_sum, std::memory_order_acq_rel,
                                             std::memory_order_relaxed)) {
            gain += seen - win_sum;
            if (child_counts(child) == std::pair{cw, cv} && load(edge.visits) == e_visits) {
              break;
            }
          }
          if (load(edge.shared) != 0) {
            break;
          }
        }
      }
      child_win =
          std::atomic_ref<std::int64_t>{parent.win_sum}.fetch_add(gain, std::memory_order_acq_rel) +
          gain;
      if (judgement.draw) {
        std::atomic_ref<std::uint32_t>{shape(path.nodes[level]).draws}.fetch_add(
            1U, std::memory_order_relaxed);
      }
    }
  }

  // A node's win sum and visits while threads search: the win sum first, so that the visits
  // include every visit whose result the win sum has (back_up_on_threads()).
  [[nodiscard]] static std::pair<std::int64_t, std::uint64_t> child_counts(
      const PuctNodeStats& node) noexcept {
    const std::int64_t win_sum =
        std::atomic_ref<std::int64_t>{const_cast<std::int64_t&>(node.win_sum)}.load(
            std::memory_order_acquire);
    return {win_sum, load(node.visits)};
  }

  // The first edge of a node as threads see it, or kNoNode while it has none to read.
  [[nodiscard]] std::uint32_t edges_now(std::uint32_t node) const noexcept {
    const std::uint32_t first =
        std::atomic_ref<std::uint32_t>{shape(node).first_edge}.load(std::memory_order_acquire);
    return first >= kAddingEdges ? kNoNode : first;
  }

  [[nodiscard]] std::uint32_t edge_count_now(std::uint32_t node) const noexcept {
    return options_.threads == 1 ? stored_edge_count(shape(node)) : shape(node).edge_count();
  }

  [[nodiscard]] std::uint32_t child_now(const PuctEdge& edge) const noexcept {
    return std::atomic_ref<std::uint32_t>{const_cast<std::uint32_t&>(edge.child)}.load(
        std::memory_order_acquire);
  }

  // Among equal visits the lower square wins. A move is read only for a visited edge, whose place
  // no sorting changes.
  [[nodiscard]] std::uint32_t most_visited_edge(std::uint32_t node) const noexcept {
    const std::uint32_t first = edges_now(node);
    if (first == kNoNode) {
      return kNoNode;
    }
    const std::uint32_t end = first + edge_count_now(node);
    std::uint32_t best = kNoNode;
    std::uint64_t best_visits = 0;
    int best_move = kCellCount;
    for (std::uint32_t index = first; index < end; ++index) {
      const std::uint64_t visits = load(edges_[index].visits);
      if (visits > best_visits ||
          (visits == best_visits && visits > 0 && edges_[index].move < best_move)) {
        best = index;
        best_visits = visits;
        best_move = edges_[index].move;
      }
    }
    return best;
  }

  // Only the edge a simulation went through gained a visit, so only it can have become the most
  // visited. Among equal visits the lower square wins.
  [[nodiscard]] bool make_best_if_most_visited(std::uint32_t edge_index) noexcept {
    if (edge_index == best_edge_) {
      return false;
    }
    if (best_edge_ != kNoNode) {
      const PuctEdge& candidate = edges_[edge_index];
      const PuctEdge& best = edges_[best_edge_];
      if (candidate.visits < best.visits ||
          (candidate.visits == best.visits && candidate.move > best.move)) {
        return false;
      }
    }
    best_edge_ = edge_index;
    return true;
  }

  [[nodiscard]] std::vector<Move> principal_variation(std::uint32_t edge_index) const {
    std::vector<Move> line;
    for (std::uint32_t edge = edge_index; edge != kNoNode;
         edge = most_visited_edge(child_now(edges_[edge]))) {
      line.push_back(Move{.square = square_from_index(edges_[edge].move)});
    }
    return line;
  }

  // Removes a node's edges, which returns its results to its own, and returns how many edges it
  // had, its header included.
  std::uint32_t drop_edges(std::uint32_t node) noexcept {
    PuctNodeShape& owner = shape(node);
    const std::uint32_t freed = owner.edge_count() + 1;
    owner.first_edge = kNoNode;
    owner.children = 0;
    owner.visited_prefix = 0;
    owner.flags &= ~(PuctNodeShape::kSortedBit | kCompact);
    record(node).base_win_sum = stats(node).win_sum;
    return freed;
  }

  template <typename Visit>
  void for_each_child(std::uint32_t node, Visit visit) const noexcept {
    const PuctNodeShape& owner = shape(node);
    std::uint32_t left = owner.children;
    if (owner.first_edge == kNoNode || left == 0) {
      return;
    }
    const std::uint32_t end = owner.first_edge + stored_edge_count(owner);
    for (std::uint32_t index = owner.first_edge; index < end; ++index) {
      const std::uint32_t child = edges_[index].child;
      if (child != kNoNode) {
        visit(child);
        if (--left == 0) {
          break;
        }
      }
    }
  }

  // Each edge adds a stone, so the recursion is no deeper than the board has squares.
  void mark_reached(std::uint32_t node, NodeMarks& kept) const noexcept {
    for_each_child(node, [this, &kept](std::uint32_t child) {
      if (!kept.kept(child)) {
        kept.keep(child);
        mark_reached(child, kept);
      }
    });
  }

  // Keeps the nodes `root` leads to, itself included. The others are those that only nodes
  // without edges now, or an earlier root, led to, and those a thread wrote for a position another
  // thread had added. Counts them in `removed` and their edges in `freed`. Marking from the root
  // reads only what stays, where removing each node whose parents had all gone read every edge
  // that went and each of its children.
  void keep_reached(std::uint32_t root, NodeMarks& kept, std::uint64_t& freed,
                    std::uint64_t& removed) const noexcept {
    kept.clear();
    kept.keep(root);
    mark_reached(root, kept);
    for (std::uint32_t node = 0; node < graph_.node_count(); ++node) {
      if (!kept.kept(node)) {
        ++removed;
        if (shape(node).first_edge != kNoNode) {
          freed += shape(node).edge_count() + 1;
        }
      }
    }
  }

  // The sweep will visit children at or beyond next. A transposition can lead behind it.
  // Finish that part now, stopping on reaching the unswept range.
  void mark_children(std::uint32_t node, std::uint32_t next, NodeMarks& kept) const noexcept {
    for_each_child(node, [this, next, &kept](std::uint32_t child) {
      if (child >= next) {
        kept.keep(child);
      } else if (!kept.kept(child)) {
        kept.keep(child);
        mark_children(child, next, kept);
      }
    });
  }

  // Keeps the subgraph of a node, which becomes the root: the nodes the old root alone leads to go,
  // which are all the nodes the new root does not lead to.
  void make_root(std::uint32_t root) {
    if (root == graph_.root) {
      return;
    }
    const std::uint32_t count = graph_.node_count();
    NodeMarks kept{count};
    kept.clear();
    kept.keep(root);
    // Most children follow their parent in allocation order. Scan in that order so we can
    // fetch edge arrays in advance instead of waiting for one child lookup after another.
    if (shape(root).children != 0) {
      constexpr std::uint32_t kPrefetch = 24;
      for (std::uint32_t node = root; node < count; ++node) {
        const std::uint32_t ahead = node + kPrefetch;
        if (ahead < count && shape(ahead).children != 0) {
          __builtin_prefetch(&edges_[shape(ahead).first_edge], 0, 0);
        }
        if (kept.kept(node)) {
          mark_children(node, node + 1, kept);
        }
      }
    }
    compact(kept, root);
  }

  // Removes the edges of the nodes other than the root with fewer visits than the smallest power
  // of two that leaves the arena and the node table at most half full, and the nodes that then no
  // edge leads to. Such a node keeps its results as its own, and the next simulation that reaches
  // it judges it again and adds its edges anew. In a tree a pruning removes the children of the
  // nodes that lose their edges, which the threshold is chosen from; in a graph a child with
  // another parent stays, so the threshold rises until the pruning frees what it must or no node is
  // left to prune.
  void make_room() {
    const std::uint32_t node_count = graph_.node_count();
    const std::uint32_t root = graph_.root;
    std::array<std::uint64_t, 65> edges_by_width{};
    std::array<std::uint64_t, 65> nodes_by_width{};
    for (std::uint32_t node = 0; node < node_count; ++node) {
      const PuctNodeShape& owner = shape(node);
      if (node == root || owner.first_edge == kNoNode) {
        continue;
      }
      const auto width = static_cast<std::size_t>(std::bit_width(stats(node).visits));
      edges_by_width[width] += owner.edge_count() + 1;
      nodes_by_width[width] += owner.children;
    }
    const std::uint64_t edges_used = graph_.edge_capacity - graph_.edge_low();
    const auto used = [&](std::uint64_t edges_freed, std::uint64_t nodes_freed) {
      const std::uint64_t nodes = node_count - std::min<std::uint64_t>(node_count, nodes_freed);
      return node_edges(static_cast<std::uint32_t>(nodes)) + edges_used -
             std::min(edges_used, edges_freed);
    };
    const auto over_target = [&](std::uint64_t edges_freed, std::uint64_t nodes_freed) {
      return used(edges_freed, nodes_freed) > graph_.edge_capacity / 2 ||
             node_count - std::min<std::uint64_t>(node_count, nodes_freed) >
                 graph_.layout.node_limit / 2;
    };
    std::size_t width = 1;
    for (std::uint64_t edges_freed = edges_by_width[0] + edges_by_width[1],
                       nodes_freed = nodes_by_width[0] + nodes_by_width[1];
         width < edges_by_width.size() - 1 && over_target(edges_freed, nodes_freed); ++width) {
      edges_freed += edges_by_width[width + 1];
      nodes_freed += nodes_by_width[width + 1];
    }

    // Every node with edges is kept to begin with: only a node that a thread wrote for a position
    // another thread had added has no parent, and nothing leads from it. A node dropped here that
    // the root then no longer reaches goes anyway, and its edges count once.
    NodeMarks kept{node_count};
    std::uint64_t dropped = 0;
    std::uint64_t freed = 0;
    std::uint64_t removed = 0;
    for (bool more = true; more; ++width) {
      const std::uint64_t threshold =
          width >= 64 ? std::numeric_limits<std::uint64_t>::max() : std::uint64_t{1} << width;
      more = false;
      for (std::uint32_t node = 0; node < node_count; ++node) {
        if (node == root || shape(node).first_edge == kNoNode || !kept.kept(node)) {
          continue;
        }
        if (stats(node).visits < threshold) {
          dropped += drop_edges(node);
        } else {
          more = true;
        }
      }
      freed = dropped;
      removed = 0;
      keep_reached(root, kept, freed, removed);
      more = more && width < 64 && over_target(freed, removed);
    }
    compact(kept, root);
    ++prunings_;
    if (!has_room(kSimulationRoom)) {
      can_make_room_ = false;
    }
  }

  // Counts the parents of the children of the edges [first, end), which have just moved to their
  // places, marks the edges shared and sets their header sync bits, and gives each edge its
  // child's index after the compaction.
  void relink(std::uint32_t first, std::uint32_t end, std::uint32_t left,
              const NodeMarks& kept) noexcept {
    if (left == 0) {
      return;
    }
    for (std::uint32_t index = first; index < end; ++index) {
      if (index + 4 < end && edges_[index + 4].child != kNoNode) {
        __builtin_prefetch(&nodes_[edges_[index + 4].child], 1, 1);
      }
      PuctEdge& edge = edges_[index];
      if (edge.child == kNoNode) {
        continue;
      }
      const std::uint32_t child_index = edge.child;
      PuctNodeRecord& child = record(child_index);
      edge.synced_visits = 0;
      const std::uint32_t pc = child.parent_count();
      if (pc == 0) {
        child.parents = (std::uint64_t{index} << PuctNodeRecord::kFirstParentShift) | 1U;
        shape(child_index).flags &= ~(PuctNodeShape::kDirty0Bit | PuctNodeShape::kDirty1Bit);
        // The child's other parents are gone, but the edge may not have read the visits they
        // gave it.
        const PuctNodeStats& results = stats(child_index);
        edge.shared = static_cast<std::uint8_t>(
            edge_win_sum(edge.visits, results.win_sum, results.visits) != edge.win_sum);
        if (edge.shared != 0) {
          set_sync_bit(index);
        }
      } else if (pc == 1) {
        shape(child_index).second_parent = index;
        shape(child_index).flags |= PuctNodeShape::kDirty0Bit | PuctNodeShape::kDirty1Bit;
        edges_[child.first_parent()].shared = 1;
        set_sync_bit(child.first_parent());
        edge.shared = 1;
        set_sync_bit(index);
        ++child.parents;
      } else if (pc == 2) {
        edges_[child.first_parent()].shared = 2;
        set_sync_bit(child.first_parent());
        edges_[shape(child_index).second_parent].shared = 2;
        set_sync_bit(shape(child_index).second_parent);
        edge.shared = 2;
        set_sync_bit(index);
        ++child.parents;
      } else {
        edge.shared = 2;
        set_sync_bit(index);
        ++child.parents;
      }
      edge.child = kept.new_index(child_index);
      if (--left == 0) {
        break;
      }
    }
  }

  // Keeps the nodes `kept` marks, which must include every child of a kept node's edges, in their
  // order at the bottom of the arena, and the edges of the kept nodes that have them in their order
  // at its top, and rebuilds the parents, the shared marks, the sync masks, and the table.
  void compact(NodeMarks& kept, std::uint32_t root) {
    kept.count();
    const std::uint32_t node_count = graph_.node_count();
    for (std::uint32_t node = 0; node < node_count; ++node) {
      if (kept.kept(node)) {
        record(node).parents = 0;
      }
    }
    // Edges move only up, over removed edges and their own places, highest first, so a move never
    // overwrites edges still to move or already moved. A position's edges are live while its node
    // is kept and names them. Each position's edges are linked to their children as they move,
    // while they are in the cache.
    std::uint32_t low = graph_.edge_capacity;
    std::uint32_t charged = graph_.edge_capacity;
    for (std::uint32_t top = graph_.edge_capacity; top > graph_.physical_low();) {
      const PuctEdge& header = edges_[top - 1];
      const std::uint32_t owner = header.child;
      const std::uint32_t count = header.move;
      const std::uint32_t first = top - 1 - count;
      top = first;
      if (!kept.kept(owner) || shape(owner).first_edge != first) {
        continue;
      }
      charged -= count + 1 + header.header_offset;
      low -= count + 1;
      if (low != first) {
        std::memmove(static_cast<void*>(&edges_[low]), &edges_[first],
                     (count + 1) * sizeof(PuctEdge));
      }
      shape(owner).first_edge = low;
      edges_[low + count].child = kept.new_index(owner);
      edges_[low + count].visits = 0;
      relink(low, low + count, shape(owner).children, kept);
    }

    for (std::uint32_t node = 0; node < node_count; ++node) {
      if (kept.kept(node)) {
        const std::uint32_t index = kept.new_index(node);
        if (index != node) {
          nodes_[index] = nodes_[node];
        }
      }
    }
    graph_.set_allocation(kept.size(), charged);
    if (graph_.packed_low != 0) {
      graph_.packed_low = low;
    }
    graph_.root = kept.new_index(root);
    if (best_edge_ != kNoNode) {
      best_edge_ = most_visited_edge(graph_.root);
    }
    rebuild_table();
  }

  PuctGraph& graph_;
  std::uint64_t* slots_;
  PuctNode* nodes_;
  PuctEdge* edges_;
  std::size_t slot_mask_;
  const SearchOptions& options_;
  const MctsNet& net_;
  int handicap_half_points_;
  std::array<Bitboard, 2> root_bits_;
  int root_mover_;
  std::uint32_t root_first_edge_ = kNoNode;
  int root_ply_ = 0;
  std::uint64_t simulations_ = 0;
  std::uint64_t reused_visits_ = 0;
  std::uint64_t depth_sum_ = 0;
  std::size_t selective_depth_ = 0;
  std::uint32_t best_edge_ = kNoNode;
  std::uint64_t prunings_ = 0;
  bool can_make_room_ = true;
  std::atomic<bool> full_{false};
  const RootExploration* exploration_ = nullptr;
  // The root's priors with the exploration's noise, by square, once the root has edges.
  std::array<double, kCellCount> explored_priors_{};
  bool explored_priors_ready_ = false;
};

}  // namespace

PuctGraph::PuctGraph(std::size_t tree_bytes)
    : layout{puct_layout(tree_bytes)},
      memory{allocate_tree_memory(layout.storage_bytes())},
      slots{static_cast<std::uint64_t*>(memory)},
      nodes{reinterpret_cast<PuctNode*>(static_cast<std::byte*>(memory) +
                                        (layout.slots * sizeof(std::uint64_t)))},
      edges{reinterpret_cast<PuctEdge*>(static_cast<std::byte*>(memory) +
                                        (layout.slots * sizeof(std::uint64_t)))},
      edge_capacity{static_cast<std::uint32_t>(layout.arena_bytes / sizeof(PuctEdge))} {
  std::fill_n(slots, layout.slots, 0);
  set_allocation(0, edge_capacity);
}

PuctGraph::~PuctGraph() { free_tree_memory(memory, layout.storage_bytes()); }

[[gnu::noinline]] SearchResult search_puct(PuctGraph& graph, const SearchOptions& options,
                                           const Position& root, int handicap_half_points,
                                           const std::optional<Position>& previous_root,
                                           const Budget& budget, const ProgressSink& progress) {
  PuctSearch search{graph, options, root, handicap_half_points, previous_root};
  if (options.threads > 1) {
    search.expand_root_for_threads(budget);
    return run_on_threads(search, budget, progress, options.threads, options.seed ^ root.hash());
  }
  return run_search(search, budget, progress);
}

ExploredSearchResult search_puct_explored(PuctGraph& graph, const SearchOptions& options,
                                          const Position& root, int handicap_half_points,
                                          std::uint64_t simulations,
                                          const RootExploration& exploration) {
  PuctSearch search{graph, options, root, handicap_half_points, std::nullopt};
  search.explore_root(exploration);
  while (search.simulations() < simulations) {
    static_cast<void>(search.run_simulation<true>());
  }
  ExploredSearchResult explored{.result = search.result()};
  search.root_priors(explored.priors);
  return explored;
}

PuctGraphReport check_puct_graph(const PuctGraph& graph) {
  PuctGraphReport report;
  const std::uint32_t node_count = graph.node_count();
  const std::uint32_t low = graph.physical_low();
  const PuctEdge* edges = graph.edges;
  report.nodes = node_count;
  const auto occupied = [&](std::uint32_t first) {
    return (static_cast<std::size_t>(node_count) * PuctLayout::kBytesPerNode) +
           (static_cast<std::size_t>(graph.edge_capacity - first) * sizeof(PuctEdge));
  };
  report.arena_bytes_used = occupied(graph.edge_low());
  report.arena_bytes_stored = occupied(low);
  const auto fail = [&report](const std::string& what) {
    if (report.failure.empty()) {
      report.failure = what;
    }
  };
  if (node_count == 0) {
    return report;
  }
  if (node_count > graph.layout.node_limit || node_edges(node_count) > graph.edge_low() ||
      graph.edge_low() > low || low > graph.edge_capacity) {
    fail("the nodes and edges overrun the arena");
    return report;
  }
  if (graph.root >= node_count || graph.record(graph.root).parent_count() != 0) {
    fail("the root is missing or has parents");
    return report;
  }

  std::vector<std::uint32_t> parents(node_count, 0);
  std::vector<std::uint64_t> edge_visits(node_count, 0);
  std::vector<std::int64_t> edge_shares(node_count, 0);
  std::vector<std::uint8_t> owned(node_count, 0);
  std::uint64_t charged = 0;
  for (std::uint32_t top = graph.edge_capacity; top > low;) {
    const PuctEdge& header = edges[top - 1];
    const std::uint32_t count = header.move;
    if (count + 1 > top - low || header.child >= node_count) {
      fail("a header names edges or a node beyond the graph");
      return report;
    }
    const std::uint32_t first = top - 1 - count;
    top = first;
    const std::uint32_t owner = header.child;
    const PuctNodeShape& shape = graph.shape(owner);
    const PositionKey& key = graph.record(owner).key;
    if (header.shared == kObsolete) {
      if (shape.first_edge == first || count != kPrefix) {
        fail("an obsolete move list is still in use");
      }
      continue;
    }
    charged += shape.edge_count() + 1;
    if (count + header.header_offset != shape.edge_count()) {
      fail("the move list has the wrong memory charge");
    }
    if (shape.first_edge != first || stored_edge_count(shape) != count || owned[owner]++ != 0) {
      fail("node " + std::to_string(owner) + " does not own its edges");
      continue;
    }
    if ((shape.flags & kCompact) != 0 &&
        (!shape.sorted() || header.header_offset == 0 || edges[first + kPrefix - 1].visits != 0)) {
      fail("a compact list has no unvisited move before its omitted tail");
    }
    ++report.expanded;
    Bitboard seen = 0;
    std::uint32_t children = 0;
    for (std::uint32_t index = first; index < first + count; ++index) {
      const PuctEdge& edge = edges[index];
      const Bitboard stone = Bitboard{1} << edge.move;
      if (edge.move >= kCellCount || (seen & stone) != 0 || ((key.low | key.high) & stone) != 0) {
        fail("node " + std::to_string(owner) + " has a repeated or occupied move");
      }
      seen |= stone;
      if ((edge.child == kNoNode) != (edge.visits == 0)) {
        fail("an edge's child and visits disagree");
      }
      if (edge.child == kNoNode) {
        continue;
      }
      if (edge.child >= node_count) {
        fail("an edge leads beyond the graph");
        continue;
      }
      ++children;
      ++parents[edge.child];
      const auto& child_record = graph.record(edge.child);
      if (graph.packed_low != 0 && child_record.parent_count() == 2) {
        const auto& child_shape = graph.shape(edge.child);
        const bool is_first = child_record.first_parent() == index;
        const auto dirty = is_first ? PuctNodeShape::kDirty0Bit : PuctNodeShape::kDirty1Bit;
        if ((!is_first && child_shape.second_parent != index) ||
            ((child_shape.flags & dirty) != 0) != (edge.shared == 1)) {
          fail("a shared child and its parent disagree on the edge or its sync state");
        }
      }
      const Player mover = position_key_side_to_move(key);
      const Bitboard player_one =
          position_key_bits(key, Player::kOne) | (mover == Player::kOne ? stone : Bitboard{0});
      const Bitboard player_two =
          position_key_bits(key, Player::kTwo) | (mover == Player::kTwo ? stone : Bitboard{0});
      if (!(graph.record(edge.child).key ==
            make_position_key(player_one, player_two, opponent(mover)))) {
        fail("an edge leads to another position than its move's");
      }
      const PuctNodeStats& child = graph.stats(edge.child);
      if (edge.shared != 0 || graph.record(edge.child).parent_count() >= 2) {
        ++report.shared_edges;
      }
      if (edge.shared == 0 &&
          edge_win_sum(edge.visits, child.win_sum, child.visits) != edge.win_sum) {
        fail("an unshared or clean edge to node " + std::to_string(edge.child) + " is out of date");
      }
      edge_visits[owner] += edge.visits;
      edge_shares[owner] += (static_cast<std::int64_t>(edge.visits) * kWinScale) - edge.win_sum;
    }
    if (children != shape.children) {
      fail("node " + std::to_string(owner) + " counts its children wrong");
    }
  }

  if (charged + graph.edge_low() != graph.edge_capacity) {
    fail("the move lists and the arena disagree on the memory charged");
  }
  std::uint64_t in_table = 0;
  for (std::size_t slot = 0; slot < graph.layout.slots; ++slot) {
    if ((graph.slots[slot] >> kSlotGenerationShift) == graph.generation) {
      ++in_table;
    }
  }
  std::uint64_t unused = 0;
  for (std::uint32_t index = 0; index < node_count; ++index) {
    const PuctNodeStats& stats = graph.stats(index);
    const PuctNodeShape& shape = graph.shape(index);
    const PuctNodeRecord& record = graph.record(index);
    const std::string name = "node " + std::to_string(index);
    if (shape.first_edge != kNoNode && owned[index] == 0) {
      fail(name + " names edges that are not its");
    }
    if (std::popcount(record.key.low) + std::popcount(record.key.high & kBoardMask) !=
        shape.ply()) {
      fail(name + " has a ply other than its stones");
    }
    if (record.parent_count() != parents[index]) {
      fail(name + " counts its parents wrong");
    }
    if (parents[index] >= 1 &&
        (record.first_parent() < low || record.first_parent() >= graph.edge_capacity ||
         edges[record.first_parent()].child != index)) {
      fail(name + " names a first parent that does not lead to it");
    }
    if (parents[index] >= 2) {
      ++report.transpositions;
    }
    if (index != graph.root && parents[index] == 0) {
      ++unused;
      if (stats.visits != 0 || shape.first_edge != kNoNode) {
        fail(name + " has results but no parent");
      }
      continue;
    }
    if (edge_visits[index] > stats.visits) {
      fail(name + " has fewer visits than its edges");
    }
    const std::int64_t win_sum = record.base_win_sum + edge_shares[index];
    const double error = std::abs(static_cast<double>(win_sum - stats.win_sum)) * kInvWinScale /
                         std::max(1.0, as_double(stats.visits));
    report.largest_win_error = std::max(report.largest_win_error, error);
    if (win_sum != stats.win_sum) {
      fail(name + " has a win sum other than its evaluations' and its edges' shares");
    }
    if (stats.visits > 0 &&
        !(stats.win_sum >= 0 &&
          stats.win_sum <= static_cast<std::int64_t>(stats.visits) * kWinScale)) {
      fail(name + " has a mean outside [0, 1]");
    }
  }
  if (in_table + unused != node_count) {
    fail("the table holds " + std::to_string(in_table) + " positions for " +
         std::to_string(node_count - unused) + " nodes");
  }
  return report;
}

}  // namespace detail

std::size_t choose_puct_edge(std::span<const PuctEdge> edges, double puct, double exploration,
                             double first_play, bool sorted) noexcept {
  return detail::choose_unshared<true>(edges, puct, exploration, first_play, sorted);
}

std::size_t choose_puct_edge_portable(std::span<const PuctEdge> edges, double puct,
                                      double exploration, double first_play, bool sorted) noexcept {
  return detail::choose_unshared<false>(edges, puct, exploration, first_play, sorted);
}

}  // namespace poe2::mcts
