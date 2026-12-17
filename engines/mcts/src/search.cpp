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
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef __linux__
#include <sys/mman.h>
#endif

#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

#include "poe2/mcts/net.hpp"
#include "poe2/minimax/evaluation.hpp"
#include "search_internal.hpp"

namespace poe2::mcts {

static_assert(kMarginUnitsPerHalfPoint == minimax::kPatternGainScale);

namespace {

using detail::Budget;
using detail::Clock;
using detail::final_margin;
using detail::load;
using detail::Random;
using detail::run_search;
using detail::win_value;
using detail::Worker;
using detail::Workers;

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
[[nodiscard]] Score play_out(Bitboard player_one_bits, Bitboard player_two_bits,
                             Player side_to_move, Random& random) noexcept {
  std::array<std::uint8_t, kCellCount> squares;
  std::uint32_t count = 0;
  for (Bitboard empty = kBoardMask & ~(player_one_bits | player_two_bits); empty != 0;
       empty &= empty - 1) {
    squares[count] = static_cast<std::uint8_t>(std::countr_zero(empty));
    ++count;
  }

  Random local_random = random;
  Bitboard movers = side_to_move == Player::kOne ? player_one_bits : player_two_bits;
  for (std::uint32_t played = 0; played < count; ++played) {
    std::swap(squares[played], squares[played + local_random.below(count - played)]);
    movers |= Bitboard{(played & 1U) ^ 1U} << squares[played];
  }
  random = local_random;

  const Bitboard player_one = side_to_move == Player::kOne ? movers : kBoardMask & ~movers;
  return 2 * (score_of_pieces(player_one) - score_of_pieces(kBoardMask & ~player_one)) -
         kReferenceHandicapHalfPoints;
}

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
        handicap_shift_{kReferenceHandicapHalfPoints - handicap_half_points} {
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

  // Whether the calling thread should prune the tree before its next simulation: when a thread
  // found no room for a node (OnThreads).
  [[nodiscard]] bool needs_room() const noexcept {
    return can_make_room_ && full_.load(std::memory_order_relaxed);
  }

  // Prunes the tree while no other thread searches.
  void make_room_on_threads() {
    full_.store(false, std::memory_order_relaxed);
    make_room();
  }

  // After the threads have stopped.
  void finish_on_threads() { best_child_ = most_visited_child(0); }

  // Returns whether the simulation made another move the most visited at the root.
#ifdef __EMSCRIPTEN__
  [[gnu::noinline]]
#endif
  bool run_simulation() {
    if (nodes_.size() >= capacity_ && can_make_room_) {
      make_room();
    }
    std::array<std::uint32_t, kCellCount + 1> path;
    std::size_t length = 0;
    std::uint32_t node = 0;
    path[length++] = node;

    Outcome outcome;
    if (options_.value == Value::kPlayout || options_.mcts_net != nullptr) {
      std::array<Bitboard, 2> bits{root_.board().bits(Player::kOne),
                                   root_.board().bits(Player::kTwo)};
      int mover = player_index(root_.side_to_move());
      int ply = root_.ply();
      while (nodes_[node].untried_moves == 0 && nodes_[node].first_child != kNoNode) {
        node = select_child(node);
        bits[static_cast<std::size_t>(mover)] |= Bitboard{1} << nodes_[node].move_index();
        mover ^= 1;
        ++ply;
        path[length++] = node;
      }
      if (nodes_[node].untried_moves != 0 && nodes_.size() < capacity_) {
        node = expand_bits(node, bits, mover, ply);
        path[length++] = node;
      }
      const Player side = mover == 0 ? Player::kOne : Player::kTwo;
      outcome =
          options_.value == Value::kPlayout
              ? outcome_of_final_margin(play_out(bits[0], bits[1], side, random_) + handicap_shift_)
              : judge_by_mcts_net(bits[0], bits[1], side, ply);
    } else {
      Position position = root_;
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
      outcome = judge_by_minimax_net(position);
    }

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
      result.average_depth_hundredths = depth_sum_ * engine::kHundredthsPerDepth / simulations_;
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
  friend class detail::OnThreads<TreeSearch>;

  // One simulation among threads, or false once the root has the visits the budget allows
  // (OnThreads).
#ifdef __EMSCRIPTEN__
  [[gnu::noinline]]
#endif
  bool simulate_on_threads(Worker& worker, std::uint64_t limit) {
    const std::atomic_ref<std::uint64_t> root_visits{nodes_[0].visits};
    if (root_visits.fetch_add(1, std::memory_order_relaxed) >= limit) {
      root_visits.fetch_sub(1, std::memory_order_relaxed);
      return false;
    }
    std::array<std::uint32_t, kCellCount + 1> path;
    std::size_t length = 0;
    std::uint32_t node = 0;
    path[length++] = node;

    Outcome outcome;
    if (options_.value == Value::kPlayout || options_.mcts_net != nullptr) {
      std::array<Bitboard, 2> bits{root_.board().bits(Player::kOne),
                                   root_.board().bits(Player::kTwo)};
      int mover = player_index(root_.side_to_move());
      int ply = root_.ply();
      while (true) {
        const Bitboard untried = load(nodes_[node].untried_moves);
        if (untried != 0) {
          const Expansion expansion =
              expand_bits_on_threads(node, untried, bits, mover, ply, worker.random);
          if (expansion.child != kNoNode) {
            path[length++] = expansion.child;
            break;
          }
          if (expansion.no_room) {
            break;
          }
        }
        const std::uint32_t first = std::atomic_ref<std::uint32_t>{nodes_[node].first_child}.load(
            std::memory_order_acquire);
        if (first == kNoNode) {
          break;
        }
        node = select_child_on_threads(node, first);
        std::atomic_ref<std::uint64_t>{nodes_[node].visits}.fetch_add(1, std::memory_order_relaxed);
        bits[static_cast<std::size_t>(mover)] |= Bitboard{1} << shared_move_index(node);
        mover ^= 1;
        ++ply;
        path[length++] = node;
      }
      const Player side = mover == 0 ? Player::kOne : Player::kTwo;
      outcome = options_.value == Value::kPlayout
                    ? outcome_of_final_margin(play_out(bits[0], bits[1], side, worker.random) +
                                              handicap_shift_)
                    : judge_by_mcts_net(bits[0], bits[1], side, ply);
    } else {
      Position position = root_;
      MoveUndo undo;
      while (true) {
        const Bitboard untried = load(nodes_[node].untried_moves);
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
        const std::uint32_t first = std::atomic_ref<std::uint32_t>{nodes_[node].first_child}.load(
            std::memory_order_acquire);
        if (first == kNoNode) {
          break;
        }
        node = select_child_on_threads(node, first);
        std::atomic_ref<std::uint64_t>{nodes_[node].visits}.fetch_add(1, std::memory_order_relaxed);
        position.make_move_unchecked(shared_move_index(node), undo);
        path[length++] = node;
      }
      outcome = judge_by_minimax_net(position);
    }

    note_margin_on_threads(outcome.margin);
    back_up_on_threads(std::span{path}.first(length), outcome);
    worker.count(length - 1);
    return true;
  }

  struct Expansion {
    std::uint32_t child = kNoNode;
    bool no_room = false;
  };

  Expansion expand_bits_on_threads(std::uint32_t parent, Bitboard untried,
                                   std::array<Bitboard, 2>& bits, int& mover, int& ply,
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
      bits[static_cast<std::size_t>(mover)] |= move;
      mover ^= 1;
      ++ply;
      nodes_.write(child, TreeNode{
                              .untried_moves = kBoardMask & ~(bits[0] | bits[1]),
                              .visits = 1,
                              .move_and_draws = static_cast<std::uint64_t>(move_index),
                          });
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

  template <bool Atomic>
  [[nodiscard]] std::uint64_t node_visits(const TreeNode& node) const noexcept {
    if constexpr (Atomic) {
      return load(node.visits);
    } else {
      return node.visits;
    }
  }

  template <bool Atomic>
  [[nodiscard]] double node_win_sum(const TreeNode& node) const noexcept {
    if constexpr (Atomic) {
      return load(node.win_sum);
    } else {
      return node.win_sum;
    }
  }

  template <bool Atomic>
  [[nodiscard]] std::uint32_t select_win_child(std::uint32_t first,
                                               double log_visits) const noexcept {
    const double exploration = options_.exploration;
    std::uint32_t best = first;
    double best_value = -std::numeric_limits<double>::infinity();
    std::uint32_t child = first;

    // NOLINTBEGIN(portability-simd-intrinsics): scalar tail covers other architectures.
#if defined(__AVX2__)
    const __m256d v_log = _mm256_set1_pd(log_visits);
    const __m256d v_expl = _mm256_set1_pd(exploration);
    __m256d v_best = _mm256_set1_pd(best_value);
    while (child != kNoNode) {
      const std::uint32_t c0 = child;
      const std::uint32_t c1 = nodes_[c0].next_sibling;
      if (c1 == kNoNode) {
        break;
      }
      const std::uint32_t c2 = nodes_[c1].next_sibling;
      if (c2 == kNoNode) {
        break;
      }
      const std::uint32_t c3 = nodes_[c2].next_sibling;
      if (c3 == kNoNode) {
        break;
      }
      child = nodes_[c3].next_sibling;
      const TreeNode& n0 = nodes_[c0];
      const TreeNode& n1 = nodes_[c1];
      const TreeNode& n2 = nodes_[c2];
      const TreeNode& n3 = nodes_[c3];
      const __m256d v_visits =
          _mm256_set_pd(static_cast<double>(static_cast<std::int64_t>(node_visits<Atomic>(n3))),
                        static_cast<double>(static_cast<std::int64_t>(node_visits<Atomic>(n2))),
                        static_cast<double>(static_cast<std::int64_t>(node_visits<Atomic>(n1))),
                        static_cast<double>(static_cast<std::int64_t>(node_visits<Atomic>(n0))));
      const __m256d v_win = _mm256_set_pd(node_win_sum<Atomic>(n3), node_win_sum<Atomic>(n2),
                                          node_win_sum<Atomic>(n1), node_win_sum<Atomic>(n0));
      const __m256d v_mean = _mm256_div_pd(v_win, v_visits);
      const __m256d v_ucb = _mm256_mul_pd(v_expl, _mm256_sqrt_pd(_mm256_div_pd(v_log, v_visits)));
      const __m256d v_val = _mm256_add_pd(v_mean, v_ucb);
      const int mask = _mm256_movemask_pd(_mm256_cmp_pd(v_val, v_best, _CMP_GT_OQ));
      if (mask != 0) {
        alignas(32) std::array<double, 4> vals{};
        _mm256_store_pd(vals.data(), v_val);
        const std::array<std::uint32_t, 4> ids{c0, c1, c2, c3};
        for (int lane = 0; lane < 4; ++lane) {
          if ((mask & (1 << lane)) != 0) {
            const double val = vals[static_cast<std::size_t>(lane)];
            if (val > best_value) {
              best = ids[static_cast<std::size_t>(lane)];
              best_value = val;
            }
          }
        }
        v_best = _mm256_set1_pd(best_value);
      }
    }
#elif defined(__wasm_simd128__)
    const v128_t v_log = wasm_f64x2_splat(log_visits);
    const v128_t v_expl = wasm_f64x2_splat(exploration);
    v128_t v_best = wasm_f64x2_splat(best_value);
    while (child != kNoNode) {
      const std::uint32_t c0 = child;
      const std::uint32_t c1 = nodes_[c0].next_sibling;
      if (c1 == kNoNode) {
        break;
      }
      child = nodes_[c1].next_sibling;
      const TreeNode& n0 = nodes_[c0];
      const TreeNode& n1 = nodes_[c1];
      const v128_t v_visits =
          wasm_f64x2_make(static_cast<double>(static_cast<std::int64_t>(node_visits<Atomic>(n0))),
                          static_cast<double>(static_cast<std::int64_t>(node_visits<Atomic>(n1))));
      const v128_t v_win = wasm_f64x2_make(node_win_sum<Atomic>(n0), node_win_sum<Atomic>(n1));
      const v128_t v_mean = wasm_f64x2_div(v_win, v_visits);
      const v128_t v_ucb = wasm_f64x2_mul(v_expl, wasm_f64x2_sqrt(wasm_f64x2_div(v_log, v_visits)));
      const v128_t v_val = wasm_f64x2_add(v_mean, v_ucb);
      const int mask = wasm_i64x2_bitmask(wasm_f64x2_gt(v_val, v_best));
      if (mask != 0) {
        if ((mask & 1) != 0) {
          const double val = wasm_f64x2_extract_lane(v_val, 0);
          if (val > best_value) {
            best = c0;
            best_value = val;
          }
        }
        if ((mask & 2) != 0) {
          const double val = wasm_f64x2_extract_lane(v_val, 1);
          if (val > best_value) {
            best = c1;
            best_value = val;
          }
        }
        v_best = wasm_f64x2_splat(best_value);
      }
    }
#elif defined(__SSE2__)
    const __m128d v_log = _mm_set1_pd(log_visits);
    const __m128d v_expl = _mm_set1_pd(exploration);
    __m128d v_best = _mm_set1_pd(best_value);
    while (child != kNoNode) {
      const std::uint32_t c0 = child;
      const std::uint32_t c1 = nodes_[c0].next_sibling;
      if (c1 == kNoNode) {
        break;
      }
      child = nodes_[c1].next_sibling;
      const TreeNode& n0 = nodes_[c0];
      const TreeNode& n1 = nodes_[c1];
      const __m128d v_visits =
          _mm_set_pd(static_cast<double>(static_cast<std::int64_t>(node_visits<Atomic>(n1))),
                     static_cast<double>(static_cast<std::int64_t>(node_visits<Atomic>(n0))));
      const __m128d v_win = _mm_set_pd(node_win_sum<Atomic>(n1), node_win_sum<Atomic>(n0));
      const __m128d v_mean = _mm_div_pd(v_win, v_visits);
      const __m128d v_ucb = _mm_mul_pd(v_expl, _mm_sqrt_pd(_mm_div_pd(v_log, v_visits)));
      const __m128d v_val = _mm_add_pd(v_mean, v_ucb);
      const int mask = _mm_movemask_pd(_mm_cmpgt_pd(v_val, v_best));
      if (mask != 0) {
        alignas(16) std::array<double, 2> vals{};
        _mm_store_pd(vals.data(), v_val);
        if ((mask & 1) != 0 && vals[0] > best_value) {
          best = c0;
          best_value = vals[0];
        }
        if ((mask & 2) != 0 && vals[1] > best_value) {
          best = c1;
          best_value = vals[1];
        }
        v_best = _mm_set1_pd(best_value);
      }
    }
#endif
    // NOLINTEND(portability-simd-intrinsics)

    for (; child != kNoNode; child = nodes_[child].next_sibling) {
      const TreeNode& node = nodes_[child];
      const auto visits = static_cast<double>(static_cast<std::int64_t>(node_visits<Atomic>(node)));
      const double value =
          (node_win_sum<Atomic>(node) / visits) + (exploration * std::sqrt(log_visits / visits));
      if (value > best_value) {
        best = child;
        best_value = value;
      }
    }
    return best;
  }

  [[nodiscard]] std::uint32_t select_child_on_threads(std::uint32_t parent,
                                                      std::uint32_t first) const noexcept {
    const double log_visits =
        std::log(static_cast<double>(static_cast<std::int64_t>(load(nodes_[parent].visits))));
    if (options_.objective == Objective::kWin) [[likely]] {
      return select_win_child<true>(first, log_visits);
    }
    const double margin_scale = std::max(
        static_cast<double>(load(highest_margin_)) - static_cast<double>(load(lowest_margin_)),
        1.0);
    std::uint32_t best = first;
    double best_value = -std::numeric_limits<double>::infinity();
    for (std::uint32_t child = first; child != kNoNode; child = nodes_[child].next_sibling) {
      TreeNode& node = nodes_[child];
      const auto visits = static_cast<double>(static_cast<std::int64_t>(load(node.visits)));
      const double mean = static_cast<double>(load(node.margin_sum)) / visits / margin_scale;
      const double value = mean + (options_.exploration * std::sqrt(log_visits / visits));
      if (value > best_value) {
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
      std::uint32_t child = nodes_[parent].first_child;
      if (child == kNoNode) {
        continue;
      }
      std::uint64_t children = 0;
      for (; child != kNoNode; child = nodes_[child].next_sibling) {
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
    std::uint32_t dest = 0;
    for (std::size_t word_index = 0; word_index < kept.word_count(); ++word_index) {
      std::uint64_t mask = kept.word(word_index);
      const auto base = static_cast<std::uint32_t>(word_index * 64);
      while (mask != 0) {
        const std::uint32_t index = base + static_cast<std::uint32_t>(std::countr_zero(mask));
        mask &= mask - 1;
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

  [[nodiscard]] Outcome judge_by_minimax_net(const Position& position) const {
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
  [[nodiscard]] Outcome judge_by_mcts_net(Bitboard player_one, Bitboard player_two,
                                          Player side_to_move, int ply) const {
    if (ply == kCellCount) {
      const Score margin =
          (2 * (score_of_pieces(player_one) - score_of_pieces(player_two))) - handicap_half_points_;
      return Outcome{.win = win_value(margin), .margin = 0, .draw = margin == 0};
    }
    LeafEvaluation eval;
    options_.mcts_net->evaluate_leaf(player_one, player_two, side_to_move, ply,
                                     handicap_half_points_, false, eval);
    const double win = value_win_chance(eval.value_logit);
    return Outcome{.win = side_to_move == Player::kOne ? win : 1.0 - win, .margin = 0};
  }

  [[nodiscard]] std::uint32_t select_child(std::uint32_t parent) const noexcept {
    const double log_visits =
        std::log(static_cast<double>(static_cast<std::int64_t>(nodes_[parent].visits)));
    if (options_.objective == Objective::kWin) [[likely]] {
      return select_win_child<false>(nodes_[parent].first_child, log_visits);
    }
    // Margins are divided by the range of final margins seen so far, so that the means of a
    // node's children span at most 1, as win rates do. Bringing them into [0, 1] would also add
    // an offset, the same for every child, which does not change the choice.
    const double margin_scale =
        std::max(static_cast<double>(highest_margin_) - static_cast<double>(lowest_margin_), 1.0);

    std::uint32_t best = nodes_[parent].first_child;
    double best_value = -std::numeric_limits<double>::infinity();
    for (std::uint32_t child = nodes_[parent].first_child; child != kNoNode;
         child = nodes_[child].next_sibling) {
      const TreeNode& node = nodes_[child];
      const auto visits = static_cast<double>(static_cast<std::int64_t>(node.visits));
      const double mean = static_cast<double>(node.margin_sum) / visits / margin_scale;
      const double value = mean + (options_.exploration * std::sqrt(log_visits / visits));
      if (value > best_value) {
        best = child;
        best_value = value;
      }
    }
    return best;
  }

  [[nodiscard]] std::uint32_t expand_bits(std::uint32_t parent, std::array<Bitboard, 2>& bits,
                                          int& mover, int& ply) {
    const int move_index = random_square(nodes_[parent].untried_moves, random_);
    const Bitboard move = Bitboard{1} << move_index;
    nodes_[parent].untried_moves &= ~move;

    bits[static_cast<std::size_t>(mover)] |= move;
    mover ^= 1;
    ++ply;
    const auto child = static_cast<std::uint32_t>(nodes_.size());
    nodes_.push_back(TreeNode{
        .untried_moves = kBoardMask & ~(bits[0] | bits[1]),
        .next_sibling = nodes_[parent].first_child,
        .move_and_draws = static_cast<std::uint64_t>(move_index),
    });
    nodes_[parent].first_child = child;
    return child;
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
  // With threads: whether a thread found the tree full.
  std::atomic<bool> full_{false};
};

}  // namespace

#ifdef __linux__
namespace {

// A tree on Linux lies in pages of 2 MiB, which the kernel backs with huge pages where it can: a
// search reads nodes all over the tree, and with pages of 4 KiB many of the reads that missed the
// caches also missed the processor's cache of page addresses (its TLB). Searches of 3 s ran 2.5 to
// 5.5% more simulations on one thread (docs/research-log.md, 2026-12-14). The browser package
// keeps its memory as small as the tree, so this is for native builds alone.
constexpr std::size_t kHugePageBytes = std::size_t{2} << 20;

[[nodiscard]] std::size_t tree_bytes(std::size_t bytes) noexcept {
  return (bytes + kHugePageBytes - 1) / kHugePageBytes * kHugePageBytes;
}

template <typename Node>
[[nodiscard]] Node* allocate_tree(std::size_t capacity) {
  if (capacity == 0) {
    return nullptr;
  }
  return static_cast<Node*>(detail::allocate_tree_memory(capacity * sizeof(Node)));
}

template <typename Node>
void free_tree(Node* nodes, std::size_t capacity) noexcept {
  if (nodes != nullptr) {
    detail::free_tree_memory(nodes, capacity * sizeof(Node));
  }
}

}  // namespace

void* detail::allocate_tree_memory(std::size_t bytes) {
  const std::size_t rounded = tree_bytes(bytes);
  void* memory = ::operator new(rounded, std::align_val_t{kHugePageBytes});
  // Only advice: without huge pages the tree works as before.
  static_cast<void>(madvise(memory, rounded, MADV_HUGEPAGE));
  return memory;
}

void detail::free_tree_memory(void* memory, std::size_t bytes) noexcept {
  ::operator delete(memory, tree_bytes(bytes), std::align_val_t{kHugePageBytes});
}

template <typename Node>
Nodes<Node>::Nodes(std::size_t capacity)
    : nodes_{allocate_tree<Node>(capacity)}, capacity_{capacity} {}

template <typename Node>
Nodes<Node>::~Nodes() {
  free_tree(nodes_, capacity_);
}
#else
template <typename Node>
Nodes<Node>::Nodes(std::size_t capacity)
    : nodes_{std::allocator<Node>{}.allocate(capacity)}, capacity_{capacity} {}

template <typename Node>
Nodes<Node>::~Nodes() {
  std::allocator<Node>{}.deallocate(nodes_, capacity_);
}

namespace {

constexpr std::size_t kNodeAlignment = 64;

}  // namespace

void* detail::allocate_tree_memory(std::size_t bytes) {
  return ::operator new(bytes, std::align_val_t{kNodeAlignment});
}

void detail::free_tree_memory(void* memory, std::size_t bytes) noexcept {
  ::operator delete(memory, bytes, std::align_val_t{kNodeAlignment});
}
#endif

template <typename Node>
void Nodes<Node>::push_back(const Node& node) noexcept {
  std::construct_at(&nodes_[size_], node);
  ++size_;
}

template <typename Node>
void Nodes<Node>::write(std::uint32_t index, const Node& node) noexcept {
  std::construct_at(&nodes_[index], node);
}

template <typename Node>
std::uint32_t Nodes<Node>::claim(std::size_t count) noexcept {
  const std::atomic_ref<std::size_t> size{size_};
  std::size_t index = size.load(std::memory_order_relaxed);
  do {
    if (count > capacity_ - index) {
      return kNoNode;
    }
  } while (!size.compare_exchange_weak(index, index + count, std::memory_order_relaxed));
  return static_cast<std::uint32_t>(index);
}

template class Nodes<TreeNode>;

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
  return options;
}

}  // namespace

Search::Search(const SearchOptions& options)
    : options_{checked(options)},
      net_{options.net != nullptr ? options.net : minimax::default_net()},
      node_capacity_{
          options.selection == Selection::kPuct
              ? puct_layout(options.tree_bytes).node_limit
              : std::clamp<std::size_t>(options.tree_bytes / sizeof(TreeNode), 1, kNoNode)},
      nodes_{options.selection == Selection::kPuct ? 0 : node_capacity_},
      graph_{options.selection == Selection::kPuct
                 ? std::make_unique<detail::PuctGraph>(options.tree_bytes)
                 : nullptr} {}

Search::~Search() = default;

const SearchOptions& Search::options() const noexcept { return options_; }

const minimax::Net& Search::net() const noexcept { return *net_; }

std::size_t Search::node_capacity() const noexcept { return node_capacity_; }

std::size_t Search::tree_storage_bytes() const noexcept {
  return graph_ != nullptr ? graph_->layout.storage_bytes() : node_capacity_ * sizeof(TreeNode);
}

PuctGraphReport Search::check_graph() const {
  return graph_ != nullptr ? detail::check_puct_graph(*graph_) : PuctGraphReport{};
}

[[gnu::noinline]] SearchResult Search::search(const Position& position,
                                              const engine::EngineLimits& limits,
                                              int handicap_half_points,
                                              const ProgressSink& progress) {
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
    return detail::search_puct(*graph_, options_, position, handicap_half_points, previous_root,
                               budget, progress);
  }
  TreeSearch tree{nodes_,   node_capacity_,       options_,     net_->pattern_gain(),
                  position, handicap_half_points, previous_root};
  if (options_.threads > 1) {
    return detail::run_on_threads(tree, budget, progress, options_.threads,
                                  options_.seed ^ position.hash());
  }
  return run_search(tree, budget, progress);
}

ExploredSearchResult Search::search_explored(const Position& position, std::uint64_t simulations,
                                             int handicap_half_points,
                                             const RootExploration& exploration) {
  if (options_.selection != Selection::kPuct || options_.threads != 1) {
    throw std::invalid_argument{"a root is explored by PUCT on one thread"};
  }
  if (simulations == 0 || position.legal_moves() == 0) {
    throw std::invalid_argument{"an explored search needs simulations and a move to make"};
  }
  if (std::abs(handicap_half_points) > kLargestNetHandicapHalfPoints) {
    throw std::invalid_argument{"an MCTS net searches with a handicap of at most " +
                                std::to_string(kLargestNetHandicapHalfPoints) +
                                " half-points either way"};
  }
  tree_root_ = position;
  tree_handicap_half_points_ = handicap_half_points;
  return detail::search_puct_explored(*graph_, options_, position, handicap_half_points,
                                      simulations, exploration);
}

void Search::new_game() noexcept { tree_root_.reset(); }

}  // namespace poe2::mcts
