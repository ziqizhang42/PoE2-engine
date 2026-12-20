#include "poe2/minimax/search.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>

#if defined(__AVX512VBMI__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif

#include "evaluation_inputs.hpp"
#include "poe2/minimax/evaluation.hpp"
#include "poe2/move.hpp"
#include "poe2/symmetry.hpp"

namespace poe2::minimax {

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kChildKeySetCapacity = 64;
constexpr std::size_t kPlyCount = static_cast<std::size_t>(kCellCount) + 1;
constexpr std::uint64_t kDeadlineCheckInterval = 256;
constexpr Score kSearchInfinity = std::numeric_limits<Score>::max();
using HistoryScore = std::int16_t;
using HistoryScores = std::array<std::array<HistoryScore, kCellCount>, 2>;
constexpr int kHistoryScoreLimit = 16'384;
// History can outweigh a small difference in the square's value.
constexpr int kHistoryUnitsPerPoint = 4'096;
// On a 7x7 board, one placement can join two length-three runs in each of four directions:
// 4 * (64 - 4 - 4) = 224 points.
constexpr Score kMaximumMoveScoreGain = 224;
// A node searches this many moves at full depth before it tries the rest kLateMoveReduction
// plies shallower. A reduced move at the minimum depth is asked at depth zero, its static value.
constexpr int kFullDepthMoves = 4;
constexpr int kLateMoveReduction = 2;
constexpr int kReductionMinimumDepth = kLateMoveReduction + 1;
// Threads that search together share out the moves of a node only from this depth up; below it a
// subtree is too small to be worth it. Depths 2 to 5 measured the same.
constexpr int kDeferralMinimumDepth = 3;
static_assert(std::has_single_bit(kChildKeySetCapacity));
static_assert(kChildKeySetCapacity > static_cast<std::size_t>(kCellCount));
static_assert(std::has_single_bit(kDeadlineCheckInterval));
static_assert(kBoardSize == 7);
static_assert(kCellCount <= std::numeric_limits<std::uint8_t>::max());
static_assert(kMaximumMoveScoreGain <= std::numeric_limits<std::uint8_t>::max());

struct SearchBudget {
  Clock::time_point deadline = Clock::time_point::max();
  std::uint64_t node_limit = 0;
  engine::StopSignal stop;
  bool reduce_late_moves = false;
};

[[nodiscard]] SearchBudget make_search_budget(const engine::EngineLimits& limits) noexcept {
  SearchBudget budget;
  // A move time the clock cannot represent keeps the time point's maximum, a deadline that
  // never arrives, and still makes this a timed search.
  const bool has_deadline = limits.move_time.has_value() && limits.move_time->count() > 0;
  if (has_deadline) {
    budget.deadline =
        engine::deadline_after(Clock::now(), *limits.move_time).value_or(Clock::time_point::max());
  }
  budget.node_limit = limits.nodes.value_or(0);
  budget.stop = limits.stop;
  // A requested depth means that depth for every move.
  budget.reduce_late_moves = (has_deadline || budget.node_limit != 0) && !limits.depth.has_value();
  return budget;
}

[[nodiscard]] bool has_time_limit(const engine::EngineLimits& limits) noexcept {
  return limits.move_time.has_value() && limits.move_time->count() > 0;
}

[[nodiscard]] bool has_node_limit(const engine::EngineLimits& limits) noexcept {
  return limits.nodes.has_value() && *limits.nodes > 0;
}

[[nodiscard]] bool has_depth_limit(const engine::EngineLimits& limits) noexcept {
  return limits.depth.has_value() && *limits.depth > 0;
}

[[nodiscard]] int terminal_depth_with(Evaluator evaluator, const Position& position) noexcept {
  const int empty_count = position.board().empty_count();
  if (empty_count == 0) {
    return 0;
  }
  // A closure leaf resolves up to two remaining placements. Keep one explicit root ply so the
  // search still returns a move when two or fewer squares remain.
  return evaluator == Evaluator::kStatic ? empty_count : std::max(1, empty_count - 2);
}

struct SearchCounters {
  std::uint64_t nodes = 0;
  std::uint64_t tt_probes = 0;
  std::uint64_t tt_hits = 0;
  std::uint64_t tt_cutoffs = 0;
  std::uint64_t alpha_beta_cutoffs = 0;
  std::uint64_t tt_stores = 0;
  std::uint64_t symmetry_prunes = 0;
  std::uint64_t score_gain_evaluations = 0;
  std::uint64_t static_evaluations = 0;
  std::uint64_t closure_evaluations = 0;
  std::uint64_t closure_gain_queries = 0;
  std::uint64_t model_evaluations = 0;
  std::uint64_t model_gain_queries = 0;
  std::uint64_t history_updates = 0;
  std::uint64_t history_maluses = 0;
  // Entries a shared search put in empty slots, which the table counts only when told.
  std::uint64_t shared_insertions = 0;
  std::uint64_t deferred_moves = 0;

  SearchCounters& operator+=(const SearchCounters& other) noexcept {
    nodes += other.nodes;
    tt_probes += other.tt_probes;
    tt_hits += other.tt_hits;
    tt_cutoffs += other.tt_cutoffs;
    alpha_beta_cutoffs += other.alpha_beta_cutoffs;
    tt_stores += other.tt_stores;
    symmetry_prunes += other.symmetry_prunes;
    score_gain_evaluations += other.score_gain_evaluations;
    static_evaluations += other.static_evaluations;
    closure_evaluations += other.closure_evaluations;
    closure_gain_queries += other.closure_gain_queries;
    model_evaluations += other.model_evaluations;
    model_gain_queries += other.model_gain_queries;
    history_updates += other.history_updates;
    history_maluses += other.history_maluses;
    shared_insertions += other.shared_insertions;
    deferred_moves += other.deferred_moves;
    return *this;
  }
};

// The positions that threads searching together are searching right now, so that a thread can
// put off a move whose position another thread is already searching. Only a hint: a mark that is
// lost, overwritten or matched by another position changes the order of moves, never a result.
class BusyPositions final {
 public:
  [[nodiscard]] bool contains(PositionHash hash) const noexcept {
    const std::uint32_t tag = tag_of(hash);
    return std::ranges::any_of(set_of(hash), [tag](const std::atomic<std::uint32_t>& way) {
      return way.load(std::memory_order_relaxed) == tag;
    });
  }

  void add(PositionHash hash) noexcept {
    const std::uint32_t tag = tag_of(hash);
    Set& ways = set_of(hash);
    for (std::atomic<std::uint32_t>& way : ways) {
      std::uint32_t expected = kEmpty;
      if (way.compare_exchange_strong(expected, tag, std::memory_order_relaxed) ||
          expected == tag) {
        return;
      }
    }
    ways[0].store(tag, std::memory_order_relaxed);
  }

  void remove(PositionHash hash) noexcept {
    const std::uint32_t tag = tag_of(hash);
    for (std::atomic<std::uint32_t>& way : set_of(hash)) {
      std::uint32_t expected = tag;
      if (way.compare_exchange_strong(expected, kEmpty, std::memory_order_relaxed)) {
        return;
      }
    }
  }

 private:
  static constexpr std::size_t kSets = 4'096;
  static constexpr std::size_t kWays = 4;
  static constexpr std::uint32_t kEmpty = 0;
  static_assert(std::has_single_bit(kSets));
  using Set = std::array<std::atomic<std::uint32_t>, kWays>;

  // The set comes from the low bits of the hash and the tag from the high ones, which is never
  // kEmpty.
  [[nodiscard]] static std::uint32_t tag_of(PositionHash hash) noexcept {
    return static_cast<std::uint32_t>(hash >> 32U) | 1U;
  }
  [[nodiscard]] Set& set_of(PositionHash hash) noexcept {
    return sets_[static_cast<std::size_t>(hash) & (kSets - 1)];
  }
  [[nodiscard]] const Set& set_of(PositionHash hash) const noexcept {
    return sets_[static_cast<std::size_t>(hash) & (kSets - 1)];
  }

  std::array<Set, kSets> sets_{};
};

// What a thread that searches with others shares with them besides the table: the positions they
// are all searching, and for a helper, how it is told to stop and where it shows how many
// positions it has searched.
struct ThreadLink {
  BusyPositions* busy_positions = nullptr;
  std::stop_token stop;
  std::atomic<std::uint64_t>* published_nodes = nullptr;
};

// One thread's search state. A shared state belongs to one of several threads that search the
// same position together: it uses the table operations meant for that, and a helper's state also
// stops when its link asks.
template <bool Shared>
class SearchState final {
 public:
  SearchState(SearchBudget budget, TranspositionTable& table, HistoryScores& history_scores,
              LeafEvaluator evaluator, const Position& root, ThreadLink link = {})
      : deadline_(budget.deadline),
        node_limit_(budget.node_limit),
        stop_(budget.stop),
        reduce_late_moves_(budget.reduce_late_moves),
        terminal_depth_(terminal_depth_with(evaluator.kind, root)),
        table_(table),
        history_scores_(history_scores),
        evaluator_(evaluator.kind),
        tables_(evaluator.tables),
        link_(std::move(link)) {
    inputs_[0].reset(root);
    assert(!Shared || link_.busy_positions != nullptr);
  }

  static constexpr bool kShared = Shared;

  [[nodiscard]] BusyPositions& busy_positions() const noexcept { return *link_.busy_positions; }

  template <bool CheckTime, bool CheckNodes>
  [[nodiscard]] bool enter_node() noexcept {
    static_assert(!Shared || !CheckNodes, "a search with a node limit runs on one thread");
    if constexpr (CheckNodes) {
      if (counters_.nodes >= node_limit_) {
        return false;
      }
    }
    // A steady-clock query at every node is measurable work in this very small-node search.
    // Sampling still bounds deadline overshoot to a small fraction of a millisecond at normal
    // search rates, while keeping the hot path to an increment and a predictable branch. A
    // helper is asked to stop at the same points.
    if constexpr (CheckTime || Shared) {
      if ((counters_.nodes & (kDeadlineCheckInterval - 1)) == 0 && should_stop<CheckTime>()) {
        return false;
      }
    }

    ++counters_.nodes;
    return true;
  }

  [[nodiscard]] std::optional<TranspositionEntry> probe(PositionKey key,
                                                        PositionHash hash) noexcept {
    ++counters_.tt_probes;
    std::optional<TranspositionEntry> entry = look_up(key, hash);
    if (entry.has_value()) {
      ++counters_.tt_hits;
    }
    return entry;
  }

  // A probe that counts as none, for reading the principal variation.
  [[nodiscard]] std::optional<TranspositionEntry> look_up(PositionKey key,
                                                          PositionHash hash) const noexcept {
    if constexpr (Shared) {
      return table_.probe_shared(key, hash);
    } else {
      return table_.probe(key, hash);
    }
  }

  void prefetch(PositionHash hash) const noexcept { table_.prefetch(hash); }

  [[nodiscard]] bool reduces_late_moves() const noexcept { return reduce_late_moves_; }
  [[nodiscard]] bool has_node_limit() const noexcept { return node_limit_ != 0; }
  void stop_reducing_late_moves() noexcept { reduce_late_moves_ = false; }

  // A finished depth gives the result of perfect play when it reaches the end of the game and
  // no move in it was reduced. Its leaves are then final positions or closures of the last two
  // placements, and the table gives it no score from a search that reduced moves.
  [[nodiscard]] bool is_exact(int depth) const noexcept {
    return !reduce_late_moves_ && depth == terminal_depth_;
  }

  void record_tt_cutoff() noexcept { ++counters_.tt_cutoffs; }
  void record_alpha_beta_cutoff(Player player, int move_index, int depth,
                                int previously_searched_move) noexcept {
    assert(move_index >= 0 && move_index < kCellCount);
    assert(depth > 0);
    ++counters_.alpha_beta_cutoffs;
    ++counters_.history_updates;

    // Shallow cutoffs vastly outnumber deep ones on this board. Weight depth aggressively so
    // cheap frontier cutoffs do not wash out the moves that prune large subtrees.
    const std::int64_t squared_depth = static_cast<std::int64_t>(depth) * depth;
    const int bonus = static_cast<int>(std::min(squared_depth * squared_depth * depth,
                                                static_cast<std::int64_t>(kHistoryScoreLimit)));
    update_history(player, move_index, bonus);
    if (previously_searched_move >= 0) {
      // Give direct pairwise feedback to the candidate that was tried immediately before the
      // cutoff. A light penalty captures the failed comparison without letting one node erase
      // evidence accumulated from many successful cutoffs.
      ++counters_.history_maluses;
      update_history(player, previously_searched_move, -bonus / 8);
    }
  }
  void record_score_gain_evaluations(std::uint64_t count) noexcept {
    counters_.score_gain_evaluations += count;
  }
  void record_static_evaluation() noexcept { ++counters_.static_evaluations; }
  void record_closure_evaluation(std::uint64_t gain_queries) noexcept {
    ++counters_.closure_evaluations;
    counters_.closure_gain_queries += gain_queries;
  }
  void record_model_evaluation(std::uint64_t gain_queries) noexcept {
    ++counters_.model_evaluations;
    counters_.model_gain_queries += gain_queries;
  }

  [[nodiscard]] bool uses_pattern_gain() const noexcept {
    return evaluator_ == Evaluator::kPatternGain;
  }
  [[nodiscard]] const PatternGainTables& tables() const noexcept { return *tables_; }

  // Brings the inputs at `ply` to `position`, which follows the position at the ply above by
  // `move_index`. That ply's inputs must be current.
  const EvaluationInputs& advance_inputs(int ply, const Position& position, int move_index,
                                         Bitboard changed_gains) noexcept {
    assert(ply > 0 && static_cast<std::size_t>(ply) < kPlyCount);
    EvaluationInputs& inputs = inputs_[static_cast<std::size_t>(ply)];
    inputs.advance(inputs_[static_cast<std::size_t>(ply) - 1], position, move_index, changed_gains);
    assert(inputs == rebuilt_inputs(position));
    return inputs;
  }
  [[nodiscard]] const MoveGains& gains(int ply) const noexcept {
    return inputs_[static_cast<std::size_t>(ply)].gains;
  }
  [[nodiscard]] const LinePatterns::Patterns& patterns(int ply) const noexcept {
    // The ordering counts both colors equally.
    return inputs_[static_cast<std::size_t>(ply)].patterns.seen_by(Player::kOne);
  }
  [[nodiscard]] Score public_score(Score value) const noexcept {
    return uses_pattern_gain() ? round_pattern_gain_evaluation(static_cast<FixedEvaluation>(value))
                               : value;
  }

  void store(PositionKey key, PositionHash hash, TranspositionValue value) {
    if constexpr (Shared) {
      const SharedStore outcome = table_.store_shared(key, hash, value);
      if (outcome == SharedStore::kInserted) {
        ++counters_.shared_insertions;
      }
      if (outcome == SharedStore::kInserted || outcome == SharedStore::kReplaced) {
        ++counters_.tt_stores;
      }
    } else if (table_.store(key, hash, value)) {
      ++counters_.tt_stores;
    }
  }

  void record_symmetry_prunes(std::uint64_t count) noexcept { counters_.symmetry_prunes += count; }
  void record_deferred_move() noexcept { ++counters_.deferred_moves; }

  void clear_principal_variation(int ply) noexcept {
    principal_variation_lengths_[static_cast<std::size_t>(ply)] = 0;
  }

  void prepend_principal_variation(int ply, Move move) noexcept {
    const std::size_t index = static_cast<std::size_t>(ply);
    const std::size_t child_index = index + 1;
    assert(child_index < kPlyCount);
    const std::uint8_t child_length = principal_variation_lengths_[child_index];

    principal_variations_[index][0] = move;
    for (std::uint8_t offset = 0; offset < child_length; ++offset) {
      principal_variations_[index][static_cast<std::size_t>(offset) + 1] =
          principal_variations_[child_index][offset];
    }
    principal_variation_lengths_[index] = static_cast<std::uint8_t>(child_length + 1);
  }

  [[nodiscard]] const std::array<Move, kCellCount>& principal_variation(int ply) const noexcept {
    return principal_variations_[static_cast<std::size_t>(ply)];
  }

  [[nodiscard]] std::size_t principal_variation_length(int ply) const noexcept {
    return principal_variation_lengths_[static_cast<std::size_t>(ply)];
  }

  [[nodiscard]] std::uint64_t nodes() const noexcept { return counters_.nodes; }
  [[nodiscard]] const SearchCounters& counters() const noexcept { return counters_; }
  [[nodiscard]] int evaluation_scale() const noexcept {
    return uses_pattern_gain() ? kPatternGainScale : 1;
  }
  [[nodiscard]] HistoryScore history_score(Player player, int move_index) const noexcept {
    assert(move_index >= 0 && move_index < kCellCount);
    return history_scores_[static_cast<std::size_t>(player_index(player))]
                          [static_cast<std::size_t>(move_index)];
  }
  [[nodiscard]] std::uint64_t maximum_history_score() const noexcept {
    std::uint64_t maximum = 0;
    for (const auto& player_scores : history_scores_) {
      for (const HistoryScore score : player_scores) {
        maximum = std::max(maximum, static_cast<std::uint64_t>(std::max<HistoryScore>(score, 0)));
      }
    }
    return maximum;
  }

 private:
  template <bool CheckTime>
  [[nodiscard]] bool should_stop() noexcept {
    if constexpr (Shared) {
      if (link_.published_nodes != nullptr) {
        link_.published_nodes->store(counters_.nodes, std::memory_order_relaxed);
      }
      if (link_.stop.stop_requested()) {
        return true;
      }
    }
    if constexpr (CheckTime) {
      return stop_.requested() || Clock::now() >= deadline_;
    } else {
      return false;
    }
  }

  [[nodiscard]] static EvaluationInputs rebuilt_inputs(const Position& position) noexcept {
    EvaluationInputs inputs;
    inputs.reset(position);
    return inputs;
  }

  void update_history(Player player, int move_index, int bonus) noexcept {
    assert(move_index >= 0 && move_index < kCellCount);
    assert(bonus >= -kHistoryScoreLimit && bonus <= kHistoryScoreLimit);
    HistoryScore& score = history_scores_[static_cast<std::size_t>(player_index(player))]
                                         [static_cast<std::size_t>(move_index)];
    const int magnitude = bonus < 0 ? -bonus : bonus;
    // Gravity keeps the compact signed score responsive as it approaches either bound.
    const int updated =
        static_cast<int>(score) + bonus - static_cast<int>(score) * magnitude / kHistoryScoreLimit;
    score = static_cast<HistoryScore>(std::clamp(updated, -kHistoryScoreLimit, kHistoryScoreLimit));
  }

  Clock::time_point deadline_;
  std::uint64_t node_limit_;
  engine::StopSignal stop_;
  bool reduce_late_moves_;
  int terminal_depth_;
  TranspositionTable& table_;
  HistoryScores& history_scores_;
  Evaluator evaluator_;
  const PatternGainTables* tables_;
  std::array<EvaluationInputs, kPlyCount> inputs_{};
  std::array<std::array<Move, kCellCount>, kPlyCount> principal_variations_{};
  std::array<std::uint8_t, kPlyCount> principal_variation_lengths_{};
  SearchCounters counters_;
  ThreadLink link_;
};

class ChildKeySet final {
 public:
  void clear() noexcept { occupied_ = 0; }

  [[nodiscard]] bool insert(PositionKey key, PositionHash hash) noexcept {
    std::size_t index = static_cast<std::size_t>(hash) & (kChildKeySetCapacity - 1);

    for (std::size_t probe = 0; probe < kChildKeySetCapacity; ++probe) {
      const std::uint64_t occupied_bit = std::uint64_t{1} << index;
      if ((occupied_ & occupied_bit) == 0) {
        occupied_ |= occupied_bit;
        keys_[index] = key;
        return true;
      }
      if (keys_[index] == key) {
        return false;
      }
      index = (index + 1) & (kChildKeySetCapacity - 1);
    }

    assert(false && "child-key set cannot fill with at most 49 successors");
    return false;
  }

 private:
  std::array<PositionKey, kChildKeySetCapacity> keys_{};
  std::uint64_t occupied_ = 0;
};

class IdentityPolicy final {
 public:
  static constexpr bool kUsesSymmetry = false;

  explicit IdentityPolicy(const Position&) noexcept {}

  [[nodiscard]] static CanonicalPositionView current_view(const Position& position) noexcept {
    return CanonicalPositionView{
        .key = position.key(),
        .hash = position.hash(),
    };
  }

  [[nodiscard]] static CanonicalPositionView preview_move(int, const CanonicalPositionView& current,
                                                          int move_index) noexcept {
    const Player player = position_key_side_to_move(current.key);
    Bitboard player_one = position_key_bits(current.key, Player::kOne);
    Bitboard player_two = position_key_bits(current.key, Player::kTwo);
    if (player == Player::kOne) {
      player_one |= Bitboard{1} << move_index;
    } else {
      player_two |= Bitboard{1} << move_index;
    }

    return CanonicalPositionView{
        .key = make_position_key(player_one, player_two, opponent(player)),
        .hash = update_position_hash(current.hash, player, move_index),
    };
  }

  static void start_node(int) noexcept {}
  [[nodiscard]] static bool has_equivalent_moves(int) noexcept { return false; }
  [[nodiscard]] static Bitboard move_orbit(int, int move_index) noexcept {
    return Bitboard{1} << move_index;
  }
};

class D4Policy final {
 public:
  static constexpr bool kUsesSymmetry = true;

  explicit D4Policy(const Position& position) noexcept : tracker_(position.key()) {
    assert(tracker_.hash() == position.hash());
  }

  [[nodiscard]] CanonicalPositionView current_view(const Position&) const noexcept {
    return tracker_.canonical_view();
  }

  [[nodiscard]] CanonicalPositionView preview_move(int ply, const CanonicalPositionView& current,
                                                   int move_index) const noexcept {
    // The canonical key compares Player One's stones first. If they have a unique
    // minimum orientation, no placement by Player Two can change it.
    if (stabilizer_masks_[static_cast<std::size_t>(ply)] == kAsymmetricOpponent &&
        position_key_side_to_move(current.key) == Player::kTwo) {
      const Bitboard move =
          transformed_move_bits[static_cast<std::size_t>(current.transform)][move_index];
      CanonicalPositionView child = current;
      child.key = make_position_key(current.key.low, current.key.high | move, Player::kOne);
      child.hash = update_position_hash(current.hash, Player::kTwo, std::countr_zero(move));
      assert(child == tracker_.preview_move(move_index));
      return child;
    }
    return tracker_.preview_move(move_index);
  }

  void start_node(int ply) noexcept {
    const std::size_t index = static_cast<std::size_t>(ply);
    // Any symmetry relating two children must fix the opponent's unchanged stones.
    if (!tracker_.has_symmetry(opponent(tracker_.side_to_move()))) {
      stabilizer_masks_[index] = kAsymmetricOpponent;
      return;
    }
    child_keys_[index].clear();
    stabilizer_masks_[index] = tracker_.stabilizer_mask();
  }

  [[nodiscard]] bool has_equivalent_moves(int ply) const noexcept {
    return stabilizer_masks_[static_cast<std::size_t>(ply)] > 1;
  }

  [[nodiscard]] Bitboard move_orbit(int ply, int move_index) const noexcept {
    const std::uint8_t stabilizer_mask = stabilizer_masks_[static_cast<std::size_t>(ply)];
    if (stabilizer_mask <= 1) {
      return Bitboard{1} << move_index;
    }
    Bitboard orbit = Bitboard{1} << move_index;

    for (std::size_t symmetry = 1; symmetry < kAllSymmetries.size(); ++symmetry) {
      if ((stabilizer_mask & (std::uint8_t{1} << symmetry)) != 0) {
        orbit |= transformed_move_bits[symmetry][move_index];
      }
    }
    return orbit;
  }

  [[nodiscard]] bool remember_child(int ply, const CanonicalPositionView& child) noexcept {
    const std::size_t index = static_cast<std::size_t>(ply);
    return stabilizer_masks_[index] == kAsymmetricOpponent ||
           child_keys_[index].insert(child.key, child.hash);
  }

  void make_move(int move_index) noexcept {
    const bool made_move = tracker_.make_move(move_index);
    assert(made_move);
    (void)made_move;
  }

  void unmake_move(int move_index) noexcept { tracker_.unmake_move(move_index); }

 private:
  // A real stabilizer always contains the identity.
  static constexpr std::uint8_t kAsymmetricOpponent = 0;
  PositionSymmetryTracker tracker_;
  std::array<ChildKeySet, kPlyCount> child_keys_{};
  std::array<std::uint8_t, kPlyCount> stabilizer_masks_{};
};

struct NodeResult {
  Score value = 0;
  std::optional<Move> best_move;
};

struct FixedPrincipalVariation {
  std::array<Move, kCellCount> moves{};
  std::size_t size = 0;
};

struct RootMoveGroup {
  PositionKey canonical_key;
  Move representative;
  Bitboard moves = 0;
};

[[nodiscard]] std::vector<RootMoveGroup> root_move_groups(const Position& position) {
  std::vector<RootMoveGroup> groups;
  groups.reserve(static_cast<std::size_t>(position.board().empty_count()));

  PositionSymmetryTracker tracker{position.key()};
  Bitboard moves = position.legal_moves();
  while (moves != 0) {
    const int move_index = std::countr_zero(moves);
    moves &= moves - Bitboard{1};
    const CanonicalPositionView child = tracker.preview_move(move_index);
    const auto existing = std::find_if(
        groups.begin(), groups.end(),
        [&child](const RootMoveGroup& group) noexcept { return group.canonical_key == child.key; });
    if (existing != groups.end()) {
      existing->moves |= Bitboard{1} << move_index;
      continue;
    }

    groups.push_back(RootMoveGroup{
        .canonical_key = child.key,
        .representative = Move{.square = square_from_index(move_index)},
        .moves = Bitboard{1} << move_index,
    });
  }

  return groups;
}

[[nodiscard]] const RootMoveGroup* find_root_move_group(const std::vector<RootMoveGroup>& groups,
                                                        Move move) noexcept {
  const Bitboard move_bit = square_bit(move.square);
  const auto group = std::find_if(groups.begin(), groups.end(),
                                  [move_bit](const RootMoveGroup& candidate) noexcept {
                                    return (candidate.moves & move_bit) != 0;
                                  });
  return group == groups.end() ? nullptr : &*group;
}

// A run of at least two scores two per adjacent pair plus 2, 4, 8, 16 per contained
// segment of length 4, 5, 6, 7. Estimate lengths 2 through 6 for both players, giving
// each other empty cell a half chance of belonging to each. In quarter points a pair
// then contributes 8, and a segment of 4 to 6 with s stones contributes 2^s (twice
// when empty). A mixed segment contributes nothing. The spare offset stays zero.
using LinePotential = std::array<std::uint8_t, kBoardSize + 1>;
constexpr int kMaximumLinePotential = 2 * 8 + 4 * 8 + 3 * 16 + 2 * 32;
static_assert(kMaximumLinePotential <= std::numeric_limits<std::uint8_t>::max());

[[nodiscard]] LinePotential line_potential(int code, int length) noexcept {
  std::array<int, kBoardSize> cells{};
  for (int& cell : cells) {
    cell = code % 3;
    code /= 3;
  }
  LinePotential potential{};
  for (int start = 0; start < length; ++start) {
    int players = 0;
    int stones = 0;
    for (int end = start; end < length; ++end) {
      players |= cells[end];
      if (players == 3) {
        break;
      }
      stones += cells[end] != 0;
      const int size = end - start + 1;
      if (size != 2 && (size < 4 || size > 6)) {
        continue;
      }
      const int weight = size == 2 ? 8 : 1 << std::max(1, stones);
      for (int offset = start; offset <= end; ++offset) {
        if (cells[offset] == 0) {
          potential[offset] += weight;
        }
      }
    }
  }
  return potential;
}

const auto kLinePotentials = []() noexcept {
  std::array<LinePotential, kPatternGainRawPatternCount> table{};
  int count = 9;
  for (int length = 2; length <= kBoardSize; ++length) {
    for (int code = 0; code < count; ++code) {
      table[pattern_gain::kPatternOffsets[length] + code] = line_potential(code, length);
    }
    count *= 3;
  }
  return table;
}();

[[nodiscard]] inline int move_potential(const LinePatterns::Patterns& patterns,
                                        int index) noexcept {
  int total = 0;
  for (const auto contribution : pattern_gain::kCellLineContributions[index].values) {
    total += kLinePotentials[patterns[contribution.line]][contribution.offset];
  }
  return total;
}

#if defined(__AVX512VBMI__) && defined(__AVX512BW__)
// In each direction seven lines have room for length-four segments. Store all seven
// results and a row of constants in one register, then shuffle into square order.
struct DirectionLayout {
  std::array<std::uint8_t, kBoardSize> lines{};
  std::array<std::uint8_t, 64> offsets{};
};

consteval DirectionLayout direction_layout(std::size_t first, std::size_t end) {
  DirectionLayout layout;
  constexpr std::uint8_t constants = kBoardSize * sizeof(LinePotential);
  layout.offsets.fill(constants);
  std::size_t count = 0;
  for (std::size_t i = first; i < end; ++i) {
    const auto& line = pattern_gain::kScoringLines[i];
    if (line.length < 4) {
      // At an empty square a pair contributes eight regardless of its neighbour.
      for (int j = 0; j < line.length; ++j) {
        const int neighbours = (j > 0) + (j + 1 < line.length);
        layout.offsets[line.cells[j]] = constants + neighbours;
      }
      continue;
    }
    layout.lines[count] = static_cast<std::uint8_t>(i);
    for (int j = 0; j < line.length; ++j) {
      layout.offsets[line.cells[j]] = static_cast<std::uint8_t>(count * sizeof(LinePotential) + j);
    }
    ++count;
  }
  assert(count == kBoardSize);
  return layout;
}

// NOLINTBEGIN(portability-simd-intrinsics): move_potential is the portable implementation.
template <std::size_t First, std::size_t End>
[[nodiscard, gnu::always_inline]] inline __m512i direction_values(
    const LinePatterns::Patterns& patterns) noexcept {
  constexpr auto layout = direction_layout(First, End);
  const auto load = [&](std::size_t i) {
    return std::bit_cast<std::int64_t>(kLinePotentials[patterns[layout.lines[i]]]);
  };
  constexpr LinePotential constants{0, 8, 16};
  const auto values = _mm512_set_epi64(std::bit_cast<std::int64_t>(constants), load(6), load(5),
                                       load(4), load(3), load(2), load(1), load(0));
  return _mm512_permutexvar_epi8(_mm512_loadu_si512(layout.offsets.data()), values);
}

using BoardPotentials = std::array<std::uint16_t, 64>;

[[nodiscard, gnu::always_inline]] inline BoardPotentials board_potentials(
    const LinePatterns::Patterns& patterns) noexcept {
  const auto horizontal = direction_values<0, 7>(patterns);
  const auto vertical = direction_values<7, 14>(patterns);
  const auto down = direction_values<14, 25>(patterns);
  const auto up = direction_values<25, 36>(patterns);
  BoardPotentials result;
  const auto sum = [&]<std::size_t Half>() {
    const auto widen = [](__m512i x) {
      return _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(x, Half));
    };
    const auto straight = _mm512_add_epi16(widen(horizontal), widen(vertical));
    const auto diagonal = _mm512_add_epi16(widen(down), widen(up));
    _mm512_storeu_si512(result.data() + Half * 32, _mm512_add_epi16(straight, diagonal));
  };
  sum.template operator()<0>();
  sum.template operator()<1>();
  return result;
}
// NOLINTEND(portability-simd-intrinsics)
#endif

class MovePicker final {
 public:
  // Inlined, as are PositionSymmetryTracker::preview_move and Position::unmake_move, which the
  // search also calls at every node: a browser's WebAssembly engine keeps no register across a
  // call (research log, 2026-12-07).
  template <typename Policy, typename State>
  [[gnu::always_inline]] MovePicker(const Position& position, Bitboard moves, int ply,
                                    const Policy& policy, State& state) {
    const Player player = position.side_to_move();
    const MoveGains& gains = state.gains(ply);
    const auto& patterns = state.patterns(ply);
    const auto append = [&](int move_index, int potential) {
      const int swing = gains.gain(Player::kOne, move_index) + gains.gain(Player::kTwo, move_index);
      // Three parts line potential to one part immediate swing, both in quarter points.
      const int order =
          (3 * potential + 4 * swing) * kOrderScale + state.history_score(player, move_index);
      const int key = order * kIndexRange - move_index;
      keys_[size_++] = key;
      best_ = std::max(best_, key);
    };
#if defined(__AVX512VBMI__) && defined(__AVX512BW__)
    // With few moves the four lookups per square cost less than scoring the whole board.
    if (!policy.has_equivalent_moves(ply) && std::popcount(moves) >= 20) {
      const auto potentials = board_potentials(patterns);
      while (moves != 0) {
        const int index = std::countr_zero(moves);
        moves &= moves - 1;
        assert(potentials[index] == move_potential(patterns, index));
        append(index, potentials[index]);
      }
    } else
#endif
    {
      while (moves != 0) {
        const int move_index = std::countr_zero(moves);
        moves &= ~policy.move_orbit(ply, move_index);
        append(move_index, move_potential(patterns, move_index));
      }
    }
    state.record_score_gain_evaluations(2 * size_);
  }

  [[nodiscard]] int next(int limit = kCellCount) noexcept {
    assert(next_ < size_);
    // Most cutoffs need only the maximum, found while scoring the moves.
    if (next_ == 0) {
      ++next_;
      return move_of(best_);
    }
    if (limit <= 8) {
      // For a short prefix, find the next distinct key instead of sorting the whole
      // list. The square tie-break makes every key unique.
      int next_best = std::numeric_limits<int>::min();
      for (std::size_t index = 0; index < size_; ++index) {
        const int key = keys_[index];
        if (key < best_) {
          next_best = std::max(next_best, key);
        }
      }
      best_ = next_best;
      ++next_;
      return move_of(best_);
    }
    if (next_ == 1) {
      for (std::size_t index = 1; index < size_; ++index) {
        const int key = keys_[index];
        std::size_t insertion = index;
        while (insertion > 0 && key > keys_[insertion - 1]) {
          keys_[insertion] = keys_[insertion - 1];
          --insertion;
        }
        keys_[insertion] = key;
      }
    }
    return move_of(keys_[next_++]);
  }

 private:
  // The blend sums four weights in quarter points over the two players.
  static constexpr int kOrderScale = kHistoryUnitsPerPoint / (4 * 4 * 2);
  static constexpr int kMaximumMovePotential =
      static_cast<int>(pattern_gain::kMaximumLinesPerCell) * kMaximumLinePotential;
  static constexpr int kMaximumOrder =
      (3 * kMaximumMovePotential + 4 * 2 * kMaximumMoveScoreGain) * kOrderScale;
  static constexpr int kIndexRange = std::bit_ceil(static_cast<unsigned>(kCellCount));
  static_assert(kMaximumOrder + kHistoryScoreLimit <=
                std::numeric_limits<int>::max() / kIndexRange);

  // Smaller square indices win ties. The low bits of the negated key recover the
  // index even when the history penalty made the order negative.
  [[nodiscard]] static int move_of(int key) noexcept { return -key & (kIndexRange - 1); }

  std::array<int, kCellCount> keys_;
  int best_ = std::numeric_limits<int>::min();
  std::size_t size_ = 0;
  std::size_t next_ = 0;
};

struct EmptyPositionView {};

template <typename Policy, bool UseTable>
using SearchPositionView =
    std::conditional_t<UseTable || Policy::kUsesSymmetry, CanonicalPositionView, EmptyPositionView>;

[[nodiscard]] std::optional<Move> remap_cached_move(const TranspositionEntry& entry,
                                                    const CanonicalPositionView& view,
                                                    Bitboard legal_moves) noexcept {
  if (!entry.value.best_move.has_value()) {
    return std::nullopt;
  }

  const Square live_square = transform_square(view.inverse_transform, *entry.value.best_move);
  if ((legal_moves & square_bit(live_square)) == 0) {
    return std::nullopt;
  }
  return Move{.square = live_square};
}

template <typename State>
void store_result(State& state, const CanonicalPositionView& view, int depth, Score value,
                  TranspositionBound bound, std::optional<Move> best_move) {
  std::optional<Square> canonical_best_move;
  if (best_move.has_value()) {
    canonical_best_move = transform_square(view.transform, best_move->square);
  }

  state.store(view.key, view.hash,
              TranspositionValue{
                  .score = value,
                  .depth = depth,
                  .bound = bound,
                  .best_move = canonical_best_move,
                  .reduced = state.reduces_late_moves(),
              });
}

// Runs `search_depth` for each depth in turn until one is cut short. A search that reduces late
// moves has no depth limit, so its last depth reaches the end of the game, and that depth is
// searched with every move at full depth, which gives the exact result. A timed search searches
// the last depth with reductions first, so that result stands when the full search is cut short.
// A node limit goes straight to the full search, even with a clock: training labels treat the
// last depth as exact. The full search ignores reduced scores and lifts both reply limits.
template <typename State, typename SearchDepth>
void deepen(State& state, int maximum_depth, const SearchDepth& search_depth) {
  const bool ends_with_full_search = state.reduces_late_moves() && maximum_depth > 0;
  const int last_depth_before_full_search =
      ends_with_full_search && state.has_node_limit() ? maximum_depth - 1 : maximum_depth;
  for (int depth = 1; depth <= last_depth_before_full_search; ++depth) {
    if (!search_depth(depth)) {
      return;
    }
  }
  if (ends_with_full_search) {
    state.stop_reducing_late_moves();
    search_depth(maximum_depth);
  }
}

// The moves a node put off because another thread was searching their positions, in the order
// they were put off, and every move of their symmetry groups. Once the node returns to them it
// puts off nothing more.
struct DeferredMoves {
  std::array<std::uint8_t, kCellCount> moves{};
  std::size_t count = 0;
  Bitboard groups = 0;
  bool returned = false;

  void put_off(int move_index, Bitboard group) noexcept {
    assert(count < moves.size());
    moves[count++] = static_cast<std::uint8_t>(move_index);
    groups |= group;
  }
};

// A search on one thread puts off no moves.
struct NoDeferredMoves {};

// A table cutoff needs only the child's key and legal moves. Play the move only
// after the probe, then restore the parent on every exit, including a timeout.
class ScopedMove final {
 public:
  ScopedMove(Position& position, int move_index) noexcept
      : position_(position), played_(move_index >= 0) {
    if (played_) {
      position_.make_move_unchecked(move_index, undo_);
    }
  }
  ScopedMove(const ScopedMove&) = delete;
  ScopedMove& operator=(const ScopedMove&) = delete;
  ~ScopedMove() {
    if (played_) {
      position_.unmake_move(undo_);
    }
  }
  [[nodiscard]] Bitboard changed_gains() const noexcept {
    return played_ ? MoveGains::changed_by(undo_) : 0;
  }

 private:
  Position& position_;
  bool played_;
  MoveUndo undo_;
};

template <typename Policy, bool UseTable, bool UseTwoPlyClosure, bool CheckTime, bool CheckNodes,
          typename State>
[[nodiscard]] std::optional<NodeResult> negamax(Position& position, int depth, int ply, Score alpha,
                                                Score beta, State& state, Policy& policy,
                                                SearchPositionView<Policy, UseTable> view,
                                                int pending_move, Bitboard legal_moves) {
  if constexpr (!UseTable) {
    state.clear_principal_variation(ply);
  }
  if (!state.template enter_node<CheckTime, CheckNodes>()) {
    return std::nullopt;
  }

  const Score original_alpha = alpha;
  const Score original_beta = beta;

  std::optional<Move> cached_move;
  if constexpr (UseTable) {
    const std::optional<TranspositionEntry> cached = state.probe(view.key, view.hash);
    if (cached.has_value()) {
      cached_move = remap_cached_move(*cached, view, legal_moves);
      const bool has_required_move = depth == 0 || legal_moves == 0 || cached_move.has_value();
      // A search that reduces nothing takes only the move from a reduced search's entry.
      const bool has_usable_score = state.reduces_late_moves() || !cached->value.reduced;
      if (has_usable_score && cached->value.depth >= depth) {
        if (cached->value.bound == TranspositionBound::kExact && has_required_move) {
          state.record_tt_cutoff();
          return NodeResult{.value = cached->value.score, .best_move = cached_move};
        }

        if (cached->value.bound == TranspositionBound::kLower && cached->value.score > alpha) {
          alpha = cached->value.score;
        } else if (cached->value.bound == TranspositionBound::kUpper &&
                   cached->value.score < beta) {
          beta = cached->value.score;
        }

        if (alpha >= beta) {
          state.record_tt_cutoff();
          return NodeResult{.value = cached->value.score, .best_move = cached_move};
        }
      }
    }
  }

  ScopedMove applied{position, pending_move};
  assert(legal_moves == position.legal_moves());
  const Bitboard changed_gains = applied.changed_gains();
  if (depth == 0 || legal_moves == 0) {
    state.record_static_evaluation();
    Score value = 0;
    const int empty_count = std::popcount(legal_moves);
    if (state.uses_pattern_gain()) {
      const std::uint64_t gain_queries = empty_count == 0 ? 0
                                         : empty_count == 1
                                             ? 1
                                             : static_cast<std::uint64_t>(2 * empty_count);
      state.record_model_evaluation(gain_queries);
      value = empty_count > 2
                  ? evaluate_pattern_gain_fixed(
                        position, legal_moves, empty_count,
                        state.advance_inputs(ply, position, pending_move, changed_gains),
                        state.tables())
                  : evaluate_pattern_gain_fixed(position, legal_moves, empty_count, state.tables());
    } else if constexpr (UseTwoPlyClosure) {
      const std::uint64_t gain_queries =
          empty_count == 1 ? 1 : static_cast<std::uint64_t>(2 * empty_count);
      state.record_closure_evaluation(gain_queries);
      value = evaluate_two_ply_closure(position, legal_moves, empty_count);
    } else {
      value = evaluate(position);
    }
    if constexpr (UseTable) {
      store_result(state, view, depth, value, TranspositionBound::kExact, std::nullopt);
    }
    return NodeResult{.value = value};
  }

  if (pending_move >= 0) {
    state.advance_inputs(ply, position, pending_move, changed_gains);
  }

  // The canonical child view is enough for deadline, TT, and leaf handling, so the symmetry
  // tracker intentionally remains at the parent until this node is known to expand.
  if constexpr (Policy::kUsesSymmetry) {
    if (pending_move >= 0) {
      policy.make_move(pending_move);
    }
  }
  const auto finish_node = [&policy, pending_move](std::optional<NodeResult> result) noexcept {
    if constexpr (Policy::kUsesSymmetry) {
      if (pending_move >= 0) {
        policy.unmake_move(pending_move);
      }
    }
    return result;
  };

  policy.start_node(ply);
  Bitboard remaining_moves = legal_moves;
  const Player player = position.side_to_move();
  NodeResult best;
  bool found_move = false;
  int previously_searched_move = -1;
  int searched_moves = 0;
  const bool reduces_late_moves = state.reduces_late_moves() && depth >= kReductionMinimumDepth;
  // Threads that search together put off a move whose position another thread is searching, and
  // come back to it after the other moves, when its score is likely in the table (simplified
  // ABDADA; Weill, "The ABDADA Distributed Minimax Search Algorithm", 1996). The first move is
  // never put off, so that each thread has a bound before the moves are shared out.
  [[maybe_unused]] std::conditional_t<State::kShared, DeferredMoves, NoDeferredMoves> deferred;
  [[maybe_unused]] bool shares_moves = false;
  if constexpr (State::kShared) {
    shares_moves = depth >= kDeferralMinimumDepth;
  }

  const auto search_move = [&](int move_index) -> bool {
    const Bitboard move_bit = Bitboard{1} << move_index;
    const Bitboard equivalent_moves = remaining_moves & policy.move_orbit(ply, move_index);
    assert((equivalent_moves & move_bit) != 0);
    remaining_moves &= ~equivalent_moves;
    SearchPositionView<Policy, UseTable> child_view;
    if constexpr (UseTable || Policy::kUsesSymmetry) {
      child_view = policy.preview_move(ply, view, move_index);
    }

    if constexpr (State::kShared) {
      if (shares_moves && found_move && !deferred.returned &&
          state.busy_positions().contains(child_view.hash)) {
        deferred.put_off(move_index, equivalent_moves);
        state.record_deferred_move();
        return true;
      }
    }
    if constexpr (Policy::kUsesSymmetry) {
      if (!policy.remember_child(ply, child_view)) {
        state.record_symmetry_prunes(std::popcount(equivalent_moves));
        return true;
      }
      state.record_symmetry_prunes(std::popcount(equivalent_moves) - 1);
    }
    if constexpr (UseTable) {
      state.prefetch(child_view.hash);
    }

    const auto search_child = [&](int child_depth, Score child_alpha) {
      return negamax<Policy, UseTable, UseTwoPlyClosure, CheckTime, CheckNodes>(
          position, child_depth, ply + 1, child_alpha, -alpha, state, policy, child_view,
          move_index, legal_moves ^ move_bit);
    };
    if constexpr (State::kShared) {
      if (shares_moves) {
        state.busy_positions().add(child_view.hash);
      }
    }
    // The ordering puts the moves most likely to be best first. A later move is first asked, at
    // reduced depth and with the narrowest window, only whether it beats the best so far. When
    // it does, it is searched again in full, so no move is accepted on the shallower search.
    std::optional<NodeResult> child;
    if (reduces_late_moves && searched_moves >= kFullDepthMoves) {
      child = search_child(depth - 1 - kLateMoveReduction, -alpha - 1);
      if (child.has_value() && -child->value > alpha) {
        child = search_child(depth - 1, -beta);
      }
    } else {
      child = search_child(depth - 1, -beta);
    }
    ++searched_moves;
    if constexpr (State::kShared) {
      if (shares_moves) {
        state.busy_positions().remove(child_view.hash);
      }
    }

    if (!child.has_value()) {
      return false;
    }

    const Score value = -child->value;
    if (!found_move || value > best.value) {
      const Move move{.square = square_from_index(move_index)};
      found_move = true;
      best.value = value;
      best.best_move = move;
      if constexpr (!UseTable) {
        state.prepend_principal_variation(ply, move);
      }
    }
    if (value > alpha) {
      alpha = value;
    }
    if (alpha >= beta) {
      state.record_alpha_beta_cutoff(player, move_index, depth, previously_searched_move);
    }
    previously_searched_move = move_index;
    return true;
  };

  if (cached_move.has_value() && !search_move(square_index(cached_move->square))) {
    return finish_node(std::nullopt);
  }

  if (alpha < beta && remaining_moves != 0) {
    MovePicker move_picker{position, remaining_moves, ply, policy, state};
    // Count distinct children, including a cached move. Never prune the root or the full
    // verification pass. These nodes, like ones with late move reductions, store reduced scores.
    const bool prune = state.reduces_late_moves() && ply > 0;
    const int limit = prune && depth <= 2 ? 4 * depth : kCellCount;
    while (remaining_moves != 0 && alpha < beta && searched_moves < limit) {
      if (!search_move(move_picker.next(limit))) {
        return finish_node(std::nullopt);
      }
    }
  }
  if constexpr (State::kShared) {
    deferred.returned = true;
    for (std::size_t index = 0; index < deferred.count && alpha < beta; ++index) {
      const int move_index = deferred.moves[index];
      remaining_moves |= deferred.groups & policy.move_orbit(ply, move_index);
      if (!search_move(move_index)) {
        return finish_node(std::nullopt);
      }
    }
  }

  assert(found_move);
  if constexpr (UseTable) {
    TranspositionBound bound = TranspositionBound::kExact;
    if (best.value <= original_alpha) {
      bound = TranspositionBound::kUpper;
    } else if (best.value >= original_beta) {
      bound = TranspositionBound::kLower;
    }
    store_result(state, view, depth, best.value, bound, best.best_move);
  }
  return finish_node(best);
}

template <typename Policy, bool UseTable, bool UseTwoPlyClosure, bool CheckTime, bool CheckNodes,
          typename State>
[[nodiscard]] std::optional<NodeResult> search_root_groups(
    Position& position, int depth, Bitboard group_representatives, State& state, Policy& policy,
    SearchPositionView<Policy, UseTable> root_view) {
  if constexpr (!UseTable) {
    state.clear_principal_variation(0);
  }
  if (!state.template enter_node<CheckTime, CheckNodes>()) {
    return std::nullopt;
  }

  policy.start_node(0);
  Bitboard remaining_moves = group_representatives;
  Score alpha = -kSearchInfinity;
  NodeResult best;
  bool found_move = false;

  const auto search_move = [&](int move_index) -> bool {
    const Bitboard move_bit = Bitboard{1} << move_index;
    const Bitboard equivalent_moves = remaining_moves & policy.move_orbit(0, move_index);
    assert((equivalent_moves & move_bit) != 0);
    remaining_moves &= ~equivalent_moves;

    SearchPositionView<Policy, UseTable> child_view;
    if constexpr (UseTable || Policy::kUsesSymmetry) {
      child_view = policy.preview_move(0, root_view, move_index);
    }

    std::optional<NodeResult> child =
        negamax<Policy, UseTable, UseTwoPlyClosure, CheckTime, CheckNodes>(
            position, depth - 1, 1, -kSearchInfinity, -alpha, state, policy, child_view, move_index,
            position.legal_moves() ^ move_bit);
    if (!child.has_value()) {
      return false;
    }

    const Score value = -child->value;
    if (!found_move || value > best.value) {
      const Move move{.square = square_from_index(move_index)};
      found_move = true;
      best.value = value;
      best.best_move = move;
      if constexpr (!UseTable) {
        state.prepend_principal_variation(0, move);
      }
    }
    if (value > alpha) {
      alpha = value;
    }
    return true;
  };

  MovePicker move_picker{position, remaining_moves, 0, policy, state};
  while (remaining_moves != 0) {
    if (!search_move(move_picker.next())) {
      return std::nullopt;
    }
  }

  assert(found_move);
  return best;
}

// One thread's search from the root: its state, its own copy of the position, and its symmetry
// bookkeeping.
template <typename Policy, bool UseTable, bool UseTwoPlyClosure, bool CheckTime, bool CheckNodes,
          bool Shared>
class RootSearch final {
 public:
  using SearchPolicy = Policy;
  static constexpr bool kUsesTable = UseTable;
  static constexpr bool kShared = Shared;
  static_assert(!Shared || UseTable, "threads search together only through a table");

  RootSearch(SearchBudget budget, TranspositionTable& table, HistoryScores& history_scores,
             LeafEvaluator evaluator, const Position& root, ThreadLink link = {})
      : state_(budget, table, history_scores, evaluator, root, std::move(link)),
        position_(root),
        policy_(position_) {
    if constexpr (UseTable || Policy::kUsesSymmetry) {
      root_view_ = policy_.current_view(position_);
    }
  }

  [[nodiscard]] SearchState<Shared>& state() noexcept { return state_; }

  [[nodiscard]] std::optional<NodeResult> search(int depth) {
    return negamax<Policy, UseTable, UseTwoPlyClosure, CheckTime, CheckNodes>(
        position_, depth, 0, -kSearchInfinity, kSearchInfinity, state_, policy_, root_view_, -1,
        position_.legal_moves());
  }

  // Searches only the given root moves, and stores nothing for the root.
  [[nodiscard]] std::optional<NodeResult> search_moves(int depth, Bitboard representatives) {
    return search_root_groups<Policy, UseTable, UseTwoPlyClosure, CheckTime, CheckNodes>(
        position_, depth, representatives, state_, policy_, root_view_);
  }

 private:
  SearchState<Shared> state_;
  Position position_;
  Policy policy_;
  SearchPositionView<Policy, UseTable> root_view_{};
};

// The threads that search beside the calling thread. Each searches the same position with the
// same budget, with its own state, position, symmetry bookkeeping and copy of the history, and
// reports nothing: what it finds reaches the calling thread's search through the shared table.
// A helper's search lives on the heap, so its thread needs little stack.
template <typename Search>
class SearchHelpers final {
 public:
  SearchHelpers() = default;
  SearchHelpers(const SearchHelpers&) = delete;
  SearchHelpers& operator=(const SearchHelpers&) = delete;
  SearchHelpers(SearchHelpers&&) = delete;
  SearchHelpers& operator=(SearchHelpers&&) = delete;
  // threads_ is destroyed after this runs, which joins the threads before their searches go.
  ~SearchHelpers() { stop_.request_stop(); }

  // The calling thread's link to the helpers, made before its search.
  [[nodiscard]] ThreadLink calling_link() {
    if constexpr (Search::kShared) {
      busy_positions_ = std::make_unique<BusyPositions>();
    }
    return ThreadLink{.busy_positions = busy_positions_.get()};
  }

  // `search_depth(search, depth)` searches one depth and says whether it finished.
  template <typename SearchDepth>
  void start(int count, SearchBudget budget, TranspositionTable& table,
             const HistoryScores& history_scores, LeafEvaluator evaluator, const Position& root,
             int maximum_depth, const SearchDepth& search_depth) {
    assert(busy_positions_ != nullptr);
    stop_ = std::stop_source{};
    helpers_.reserve(static_cast<std::size_t>(count));
    threads_.reserve(static_cast<std::size_t>(count));
    for (int index = 0; index < count; ++index) {
      helpers_.push_back(std::make_unique<Helper>(budget, table, history_scores, evaluator, root,
                                                  stop_.get_token(), *busy_positions_));
      Helper& helper = *helpers_.back();
      try {
        threads_.emplace_back([&helper, maximum_depth, search_depth] {
          deepen(helper.search.state(), maximum_depth, [&helper, &search_depth](int depth) {
            return search_depth(helper.search, depth);
          });
        });
      } catch (const std::system_error&) {
        // A search with fewer threads than asked for is still a search.
        helpers_.pop_back();
        break;
      }
    }
  }

  [[nodiscard]] int count() const noexcept { return static_cast<int>(helpers_.size()); }

  [[nodiscard]] std::uint64_t published_nodes() const noexcept {
    std::uint64_t nodes = 0;
    for (const std::unique_ptr<Helper>& helper : helpers_) {
      nodes += helper->published_nodes.load(std::memory_order_relaxed);
    }
    return nodes;
  }

  // Stops the helpers, waits for them, and returns what they counted.
  [[nodiscard]] SearchCounters finish() {
    stop_.request_stop();
    threads_.clear();
    SearchCounters counters;
    for (const std::unique_ptr<Helper>& helper : helpers_) {
      counters += helper->search.state().counters();
    }
    return counters;
  }

 private:
  struct Helper {
    Helper(SearchBudget budget, TranspositionTable& table, const HistoryScores& history,
           LeafEvaluator evaluator, const Position& root, std::stop_token stop,
           BusyPositions& busy_positions)
        : history_scores(history),
          search(budget, table, history_scores, evaluator, root,
                 ThreadLink{.busy_positions = &busy_positions,
                            .stop = std::move(stop),
                            .published_nodes = &published_nodes}) {}

    HistoryScores history_scores;
    // Written by the helper and read by the calling thread, so kept off the helper's busy lines.
    alignas(64) std::atomic<std::uint64_t> published_nodes{0};
    Search search;
  };

  std::stop_source stop_{std::nostopstate};
  // Declared before the threads, so that it outlives them.
  std::unique_ptr<BusyPositions> busy_positions_;
  std::vector<std::unique_ptr<Helper>> helpers_;
  std::vector<std::jthread> threads_;
};

// Finds the best `line_count` root move groups at `depth` in turn, each among the groups not
// ranked above it, and passes each to `on_line` when it is found. False when the search was cut
// short.
template <typename RootSearchType, typename OnLine>
[[nodiscard]] bool search_ranked_groups(RootSearchType& search, int depth, std::size_t line_count,
                                        Bitboard all_representatives,
                                        const std::vector<RootMoveGroup>& groups,
                                        const OnLine& on_line) {
  Bitboard remaining_representatives = all_representatives;
  for (std::size_t rank = 0; rank < line_count; ++rank) {
    const std::optional<NodeResult> line_result =
        search.search_moves(depth, remaining_representatives);
    if (!line_result.has_value() || !line_result->best_move.has_value()) {
      return false;
    }

    const RootMoveGroup* group = find_root_move_group(groups, *line_result->best_move);
    if (group == nullptr) {
      return false;
    }
    on_line(static_cast<int>(rank) + 1, *line_result->best_move, line_result->value, *group);
    remaining_representatives &= ~square_bit(group->representative.square);
  }
  return true;
}

// The variation follows exact entries deep enough for each ply, and follows a reduced search's
// entries only for a search that reduces too.
template <typename State>
[[nodiscard]] FixedPrincipalVariation reconstruct_identity_principal_variation(const Position& root,
                                                                               int depth,
                                                                               Move best_move,
                                                                               const State& state) {
  FixedPrincipalVariation principal_variation;
  if (depth <= 0) {
    return principal_variation;
  }

  Position position = root;
  if (!position.play(best_move.square)) {
    return principal_variation;
  }
  principal_variation.moves[principal_variation.size++] = best_move;

  for (int remaining_depth = depth - 1; remaining_depth > 0; --remaining_depth) {
    const CanonicalPositionView view = IdentityPolicy::current_view(position);
    const std::optional<TranspositionEntry> cached = state.look_up(view.key, view.hash);
    if (!cached.has_value() || cached->value.bound != TranspositionBound::kExact ||
        cached->value.depth < remaining_depth ||
        (cached->value.reduced && !state.reduces_late_moves())) {
      break;
    }

    const std::optional<Move> move = remap_cached_move(*cached, view, position.legal_moves());
    if (!move.has_value() || !position.play(move->square)) {
      break;
    }
    principal_variation.moves[principal_variation.size++] = *move;
  }

  return principal_variation;
}

template <typename State>
[[nodiscard]] FixedPrincipalVariation reconstruct_d4_principal_variation(const Position& root,
                                                                         int depth, Move best_move,
                                                                         const State& state) {
  FixedPrincipalVariation principal_variation;
  if (depth <= 0) {
    return principal_variation;
  }

  Position position = root;
  PositionSymmetryTracker tracker{root.key()};
  if (!position.play(best_move.square) || !tracker.make_move(best_move.square)) {
    return principal_variation;
  }
  principal_variation.moves[principal_variation.size++] = best_move;

  for (int remaining_depth = depth - 1; remaining_depth > 0; --remaining_depth) {
    const CanonicalPositionView view = tracker.canonical_view();
    const std::optional<TranspositionEntry> cached = state.look_up(view.key, view.hash);
    if (!cached.has_value() || cached->value.bound != TranspositionBound::kExact ||
        cached->value.depth < remaining_depth ||
        (cached->value.reduced && !state.reduces_late_moves())) {
      break;
    }

    const std::optional<Move> move = remap_cached_move(*cached, view, position.legal_moves());
    if (!move.has_value() || !position.play(move->square) || !tracker.make_move(move->square)) {
      break;
    }
    principal_variation.moves[principal_variation.size++] = *move;
  }

  return principal_variation;
}

template <typename Policy, typename State>
[[nodiscard]] FixedPrincipalVariation reconstruct_principal_variation(const Position& root,
                                                                      int depth, Move best_move,
                                                                      const State& state) {
  if constexpr (Policy::kUsesSymmetry) {
    return reconstruct_d4_principal_variation(root, depth, best_move, state);
  } else {
    return reconstruct_identity_principal_variation(root, depth, best_move, state);
  }
}

[[nodiscard]] std::vector<Move> moves_in_group(const RootMoveGroup& group) {
  std::vector<Move> moves;
  moves.reserve(static_cast<std::size_t>(std::popcount(group.moves)));
  Bitboard remaining = group.moves;
  while (remaining != 0) {
    const int move_index = std::countr_zero(remaining);
    remaining &= remaining - Bitboard{1};
    moves.push_back(Move{.square = square_from_index(move_index)});
  }
  return moves;
}

[[nodiscard]] AnalysisResult single_analysis_result(const engine::EngineResult& engine_result,
                                                    const std::vector<RootMoveGroup>& groups) {
  AnalysisResult result{
      .completed_depth = engine_result.depth,
      .nodes = engine_result.nodes,
  };
  if (engine_result.depth <= 0 || !engine_result.best_move.has_value() ||
      !engine_result.score.has_value()) {
    return result;
  }

  const RootMoveGroup* group = find_root_move_group(groups, *engine_result.best_move);
  if (group == nullptr) {
    return result;
  }
  result.lines.push_back(AnalysisLine{
      .rank = 1,
      .move = *engine_result.best_move,
      .equivalent_moves = moves_in_group(*group),
      .score = *engine_result.score,
      .principal_variation = engine_result.principal_variation,
  });
  result.exact = engine_result.exact;
  return result;
}

template <typename Policy, bool UseTable, typename State>
[[nodiscard]] AnalysisLine make_analysis_line(const Position& root, Move best_move, Score score,
                                              const RootMoveGroup& group, const State& state,
                                              int depth, int rank) {
  FixedPrincipalVariation principal_variation;
  if constexpr (!UseTable) {
    principal_variation.moves = state.principal_variation(0);
    principal_variation.size = state.principal_variation_length(0);
  } else {
    principal_variation = reconstruct_principal_variation<Policy>(root, depth, best_move, state);
  }

  if (principal_variation.size == 0) {
    principal_variation.moves[0] = best_move;
    principal_variation.size = 1;
  }

  AnalysisLine line{
      .rank = rank,
      .move = best_move,
      .equivalent_moves = moves_in_group(group),
      .score = state.public_score(score),
  };
  line.principal_variation.assign(
      principal_variation.moves.begin(),
      principal_variation.moves.begin() + static_cast<std::ptrdiff_t>(principal_variation.size));
  return line;
}

// `nodes` counts what every thread had searched when the iteration finished.
template <typename Policy, bool UseTable, typename State>
void commit_iteration(engine::EngineResult& result, const NodeResult& iteration, const State& state,
                      const Position& root, int depth, std::uint64_t nodes) {
  assert(iteration.best_move.has_value());
  if (!iteration.best_move.has_value()) {
    return;
  }

  if (result.depth > 0 && result.best_move.has_value() && result.score.has_value()) {
    result.previous_iteration = engine::CompletedSearchIteration{
        .best_move = *result.best_move,
        .score = *result.score,
        .depth = result.depth,
        .nodes = result.completed_nodes,
    };
  }

  result.best_move = iteration.best_move;
  result.score = state.public_score(iteration.value);
  result.depth = depth;
  result.exact = state.is_exact(depth);
  result.completed_nodes = nodes;

  FixedPrincipalVariation principal_variation;
  if constexpr (!UseTable) {
    principal_variation.moves = state.principal_variation(0);
    principal_variation.size = state.principal_variation_length(0);
  } else {
    principal_variation =
        reconstruct_principal_variation<Policy>(root, depth, *iteration.best_move, state);
  }

  if (principal_variation.size == 0) {
    principal_variation.moves[0] = *iteration.best_move;
    principal_variation.size = 1;
  }
  result.principal_variation.assign(
      principal_variation.moves.begin(),
      principal_variation.moves.begin() + static_cast<std::ptrdiff_t>(principal_variation.size));
}

template <typename State>
void emit_diagnostics(const engine::InfoSink& info, const State& state,
                      const SearchCounters& counters, const TranspositionTable& table,
                      int threads) {
  if (!info) {
    return;
  }

  std::ostringstream diagnostics;
  diagnostics << "ttprobes " << counters.tt_probes << " tthits " << counters.tt_hits
              << " ttcutoffs " << counters.tt_cutoffs << " abcutoffs "
              << counters.alpha_beta_cutoffs << " ttstores " << counters.tt_stores
              << " symmetryprunes " << counters.symmetry_prunes << " moveorderevals "
              << counters.score_gain_evaluations << " staticevals " << counters.static_evaluations
              << " closureevals " << counters.closure_evaluations << " closuregainqueries "
              << counters.closure_gain_queries << " gainqueries "
              << counters.score_gain_evaluations + counters.closure_gain_queries +
                     counters.model_gain_queries
              << " modelevals " << counters.model_evaluations << " modelgainqueries "
              << counters.model_gain_queries << " evalscale " << state.evaluation_scale()
              << " historyupdates " << counters.history_updates << " historymaluses "
              << counters.history_maluses << " historymax " << state.maximum_history_score()
              << " hashentries " << table.size() << " hashcapacity " << table.capacity()
              << " hashbytes " << table.storage_bytes() << " threads " << threads
              << " deferredmoves " << counters.deferred_moves;
  info(diagnostics.str());
}

// What a search reads and changes beyond its own state, and how many threads it may use.
struct SearchResources {
  TranspositionTable& table;
  HistoryScores& history_scores;
  LeafEvaluator evaluator;
  bool use_symmetry = true;
  int threads = 1;
};

// `search_depth(search, depth)` is what a helper does for each depth.
template <typename Search, typename SearchDepth>
void start_helpers(SearchHelpers<Search>& helpers, const SearchResources& resources,
                   SearchBudget budget, const Position& position, int maximum_depth,
                   const SearchDepth& search_depth) {
  if constexpr (Search::kShared) {
    helpers.start(resources.threads - 1, budget, resources.table, resources.history_scores,
                  resources.evaluator, position, maximum_depth, search_depth);
  }
}

// Runs `search_depth(depth)` for each depth on the calling thread, and calls `start_helpers()`
// once the first depth is done. That depth takes microseconds, while starting the helpers can
// take longer than a very short search, which would then finish no depth.
template <typename Search, typename StartHelpers, typename SearchDepth>
void deepen_with_helpers(Search& search, int maximum_depth, const StartHelpers& start_helpers,
                         const SearchDepth& search_depth) {
  if constexpr (Search::kShared) {
    bool helpers_started = false;
    deepen(search.state(), maximum_depth, [&](int depth) {
      if (!search_depth(depth)) {
        return false;
      }
      if (!helpers_started) {
        helpers_started = true;
        start_helpers();
      }
      return true;
    });
  } else {
    deepen(search.state(), maximum_depth, search_depth);
  }
}

// Stops the helpers and returns what every thread counted. The table then counts the entries the
// threads added.
template <typename Search>
[[nodiscard]] SearchCounters finish_search(Search& search, SearchHelpers<Search>& helpers,
                                           TranspositionTable& table) {
  SearchCounters counters = helpers.finish();
  counters += search.state().counters();
  table.add_shared_insertions(counters.shared_insertions);
  return counters;
}

template <typename Search>
[[nodiscard]] engine::EngineResult run_search(const Position& position, SearchBudget budget,
                                              int maximum_depth, const engine::InfoSink& info,
                                              const SearchResources& resources,
                                              engine::EngineResult result) {
  SearchHelpers<Search> helpers;
  Search search(budget, resources.table, resources.history_scores, resources.evaluator, position,
                helpers.calling_link());
  auto& state = search.state();
  const auto start = [&] {
    start_helpers(helpers, resources, budget, position, maximum_depth,
                  [](Search& helper, int depth) { return helper.search(depth).has_value(); });
  };

  deepen_with_helpers(search, maximum_depth, start, [&](int depth) {
    const std::optional<NodeResult> iteration = search.search(depth);
    if (!iteration.has_value()) {
      return false;
    }

    commit_iteration<typename Search::SearchPolicy, Search::kUsesTable>(
        result, *iteration, state, position, depth, state.nodes() + helpers.published_nodes());
    return true;
  });

  const SearchCounters counters = finish_search(search, helpers, resources.table);
  result.nodes = counters.nodes;
  emit_diagnostics(info, state, counters, resources.table, helpers.count() + 1);
  return result;
}

template <typename Search>
[[nodiscard]] AnalysisResult run_single_analysis(const Position& position, SearchBudget budget,
                                                 int maximum_depth,
                                                 const AnalysisProgressSink& progress,
                                                 const SearchResources& resources,
                                                 const std::vector<RootMoveGroup>& groups,
                                                 engine::EngineResult result) {
  SearchHelpers<Search> helpers;
  Search search(budget, resources.table, resources.history_scores, resources.evaluator, position,
                helpers.calling_link());
  auto& state = search.state();
  const auto start = [&] {
    start_helpers(helpers, resources, budget, position, maximum_depth,
                  [](Search& helper, int depth) { return helper.search(depth).has_value(); });
  };

  deepen_with_helpers(search, maximum_depth, start, [&](int depth) {
    const std::optional<NodeResult> iteration = search.search(depth);
    if (!iteration.has_value()) {
      return false;
    }

    const std::uint64_t nodes = state.nodes() + helpers.published_nodes();
    commit_iteration<typename Search::SearchPolicy, Search::kUsesTable>(result, *iteration, state,
                                                                        position, depth, nodes);
    result.nodes = nodes;
    progress(single_analysis_result(result, groups));
    // The callback can request a stop, and a whole depth can fit between clock checks.
    return !budget.stop.requested();
  });

  result.nodes = finish_search(search, helpers, resources.table).nodes;
  return single_analysis_result(result, groups);
}

template <typename Search>
[[nodiscard]] AnalysisResult run_multi_analysis(const Position& position, SearchBudget budget,
                                                int maximum_depth, std::size_t line_count,
                                                const AnalysisProgressSink& progress,
                                                const SearchResources& resources,
                                                const std::vector<RootMoveGroup>& groups) {
  SearchHelpers<Search> helpers;
  Search search(budget, resources.table, resources.history_scores, resources.evaluator, position,
                helpers.calling_link());
  auto& state = search.state();

  Bitboard all_representatives = 0;
  for (const RootMoveGroup& group : groups) {
    all_representatives |= square_bit(group.representative.square);
  }

  // A helper ranks the lines too, so that its table entries serve the same searches, and makes
  // no line of them.
  const auto start = [&] {
    start_helpers(helpers, resources, budget, position, maximum_depth,
                  [line_count, all_representatives, &groups](Search& helper, int depth) {
                    return search_ranked_groups(helper, depth, line_count, all_representatives,
                                                groups,
                                                [](int, Move, Score, const RootMoveGroup&) {});
                  });
  };

  AnalysisResult result;
  deepen_with_helpers(search, maximum_depth, start, [&](int depth) {
    std::vector<AnalysisLine> iteration_lines;
    iteration_lines.reserve(line_count);
    const bool iteration_complete = search_ranked_groups(
        search, depth, line_count, all_representatives, groups,
        [&](int rank, Move best_move, Score score, const RootMoveGroup& group) {
          iteration_lines.push_back(
              make_analysis_line<typename Search::SearchPolicy, Search::kUsesTable>(
                  position, best_move, score, group, state, depth, rank));
        });
    if (!iteration_complete) {
      return false;
    }

    result.lines = std::move(iteration_lines);
    result.completed_depth = depth;
    result.exact = state.is_exact(depth);
    result.nodes = state.nodes() + helpers.published_nodes();
    if (progress) {
      progress(result);
      return !budget.stop.requested();
    }
    return true;
  });

  result.nodes = finish_search(search, helpers, resources.table).nodes;
  return result;
}

// Calls `run` with the root search type for the limits and the resources. Several threads search
// together when more than one may, there is a table for them to share, and there is no node limit:
// a search with a node limit must give the same result every time, so it runs on one thread.
template <bool UseTwoPlyClosure, bool CheckTime, bool CheckNodes, typename Run>
[[nodiscard]] decltype(auto) with_root_search(const SearchResources& resources, const Run& run) {
  const bool has_table = resources.table.capacity() > 0;
  if constexpr (kMaximumSearchThreads > 1 && !CheckNodes) {
    if (resources.threads > 1 && has_table) {
      if (resources.use_symmetry) {
        return run(std::type_identity<
                   RootSearch<D4Policy, true, UseTwoPlyClosure, CheckTime, false, true>>{});
      }
      return run(std::type_identity<
                 RootSearch<IdentityPolicy, true, UseTwoPlyClosure, CheckTime, false, true>>{});
    }
  }
  if (resources.use_symmetry) {
    if (!has_table) {
      return run(std::type_identity<
                 RootSearch<D4Policy, false, UseTwoPlyClosure, CheckTime, CheckNodes, false>>{});
    }
    return run(std::type_identity<
               RootSearch<D4Policy, true, UseTwoPlyClosure, CheckTime, CheckNodes, false>>{});
  }
  if (!has_table) {
    return run(
        std::type_identity<
            RootSearch<IdentityPolicy, false, UseTwoPlyClosure, CheckTime, CheckNodes, false>>{});
  }
  return run(std::type_identity<
             RootSearch<IdentityPolicy, true, UseTwoPlyClosure, CheckTime, CheckNodes, false>>{});
}

template <typename Run>
[[nodiscard]] decltype(auto) dispatch_search(const engine::EngineLimits& limits,
                                             const SearchResources& resources, const Run& run) {
  const bool two_ply_closure = resources.evaluator.kind == Evaluator::kTwoPlyClosure;
  // A stop is read with the clock, so a search that can be stopped reads its clock, which a
  // deadline that never comes leaves without effect.
  const bool checks_clock = has_time_limit(limits) || limits.stop.given();
  const bool node_limit = has_node_limit(limits);
  if (two_ply_closure) {
    if (checks_clock) {
      return node_limit ? with_root_search<true, true, true>(resources, run)
                        : with_root_search<true, true, false>(resources, run);
    }
    return node_limit ? with_root_search<true, false, true>(resources, run)
                      : with_root_search<true, false, false>(resources, run);
  }
  if (checks_clock) {
    return node_limit ? with_root_search<false, true, true>(resources, run)
                      : with_root_search<false, true, false>(resources, run);
  }
  return node_limit ? with_root_search<false, false, true>(resources, run)
                    : with_root_search<false, false, false>(resources, run);
}

}  // namespace

Search::Search(const SearchOptions& options)
    : use_symmetry_(options.use_symmetry),
      evaluator_(options.evaluator),
      threads_(options.threads),
      net_(options.net != nullptr ? options.net : default_net()) {
  if (threads_ < 1 || threads_ > kMaximumSearchThreads) {
    throw std::invalid_argument("search threads must be from 1 through " +
                                std::to_string(kMaximumSearchThreads));
  }
  table_.resize_bytes(options.hash_bytes);
}

LeafEvaluator Search::leaf_evaluator() const noexcept {
  return LeafEvaluator{.kind = evaluator_, .tables = &net_->pattern_gain()};
}

const Net& Search::net() const noexcept { return *net_; }

int Search::threads() const noexcept { return threads_; }

// A root continues the previous one when it holds the previous root's stones, as every later
// position of a game does. The history scores then carry over, halved if the root changed, and the
// table keeps earlier searches' entries by their depths, since many of them serve this search. A
// root that does not continue the previous one starts from cleared history scores, and the table
// replaces the earlier entries it reaches first. Either way the table takes the entries the root
// cannot reach as empty slots, so a search whose root reaches nothing that earlier searches left
// searches as on a new engine.
void Search::begin_search(const Position& root) noexcept {
  const PositionKey root_key = root.key();
  const bool continues_previous_root =
      !previous_root_.has_value() || RootReach{*previous_root_, use_symmetry_}.reaches(root_key);
  if (!continues_previous_root) {
    for (auto& player_scores : history_scores_) {
      player_scores.fill(0);
    }
  } else if (previous_root_.has_value() && *previous_root_ != root_key) {
    for (auto& player_scores : history_scores_) {
      for (HistoryScore& score : player_scores) {
        score /= 2;
      }
    }
  }
  table_.begin_search(RootReach{root_key, use_symmetry_}, !continues_previous_root);
  previous_root_ = root_key;
}

void Search::new_game() noexcept {
  table_.clear();
  for (auto& player_scores : history_scores_) {
    player_scores.fill(0);
  }
  previous_root_.reset();
}

const TranspositionTable& Search::transposition_table() const noexcept { return table_; }

engine::EngineResult Search::run(const Position& position, const engine::EngineLimits& limits,
                                 const engine::InfoSink& info) {
  const Bitboard legal_moves = position.legal_moves();
  if (legal_moves == 0) {
    if (has_time_limit(limits) || has_node_limit(limits) || has_depth_limit(limits)) {
      const SearchState<false> state{make_search_budget(limits), table_, history_scores_,
                                     leaf_evaluator(), position};
      emit_diagnostics(info, state, state.counters(), table_, 1);
    }
    return {};
  }

  engine::EngineResult result{
      .best_move = Move{.square = square_from_index(std::countr_zero(legal_moves))},
  };

  if (limits.depth.has_value() && *limits.depth <= 0) {
    if (info) {
      info("error minimax_requires_positive_depth");
    }
    return result;
  }

  if (!has_time_limit(limits) && !has_node_limit(limits) && !has_depth_limit(limits)) {
    if (info) {
      info("error minimax_requires_search_limit");
    }
    return result;
  }

  int maximum_depth = terminal_depth(position);
  if (limits.depth.has_value()) {
    maximum_depth = std::clamp(*limits.depth, 0, maximum_depth);
  }
  if (maximum_depth > 0) {
    begin_search(position);
  }

  const SearchResources resources{table_, history_scores_, leaf_evaluator(), use_symmetry_,
                                  threads_};
  const SearchBudget budget = make_search_budget(limits);
  return dispatch_search(limits, resources,
                         [&]<typename RootSearchType>(std::type_identity<RootSearchType>) {
                           return run_search<RootSearchType>(position, budget, maximum_depth, info,
                                                             resources, std::move(result));
                         });
}

AnalysisResult Search::analyze(const Position& position, const engine::EngineLimits& limits,
                               int multi_pv, const AnalysisProgressSink& progress) {
  if (multi_pv <= 0 || (limits.depth.has_value() && *limits.depth <= 0)) {
    return {};
  }

  const std::vector<RootMoveGroup> groups = root_move_groups(position);
  if (multi_pv == 1 && !progress) {
    return single_analysis_result(run(position, limits, {}), groups);
  }

  const Bitboard legal_moves = position.legal_moves();
  if (legal_moves == 0 ||
      (!has_time_limit(limits) && !has_node_limit(limits) && !has_depth_limit(limits))) {
    return {};
  }

  int maximum_depth = terminal_depth(position);
  if (limits.depth.has_value()) {
    maximum_depth = std::clamp(*limits.depth, 0, maximum_depth);
  }
  if (maximum_depth > 0) {
    begin_search(position);
  }

  const SearchResources resources{table_, history_scores_, leaf_evaluator(), use_symmetry_,
                                  threads_};
  const SearchBudget budget = make_search_budget(limits);
  if (multi_pv == 1) {
    engine::EngineResult result{
        .best_move = Move{.square = square_from_index(std::countr_zero(legal_moves))},
    };
    return dispatch_search(
        limits, resources, [&]<typename RootSearchType>(std::type_identity<RootSearchType>) {
          return run_single_analysis<RootSearchType>(position, budget, maximum_depth, progress,
                                                     resources, groups, std::move(result));
        });
  }

  const std::size_t line_count = std::min(static_cast<std::size_t>(multi_pv), groups.size());
  return dispatch_search(
      limits, resources, [&]<typename RootSearchType>(std::type_identity<RootSearchType>) {
        return run_multi_analysis<RootSearchType>(position, budget, maximum_depth, line_count,
                                                  progress, resources, groups);
      });
}

std::string_view evaluator_name(Evaluator evaluator) noexcept {
  switch (evaluator) {
    case Evaluator::kStatic:
      return "static";
    case Evaluator::kTwoPlyClosure:
      return "two-ply-closure";
    case Evaluator::kPatternGain:
      return "pattern-gain";
  }
  return "unknown";
}

int Search::terminal_depth(const Position& position) const noexcept {
  return terminal_depth_with(evaluator_, position);
}

}  // namespace poe2::minimax
