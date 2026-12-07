# Game API

The game library exposes one authoritative rules layer and optional search helpers.

## Core Concepts

- `poe2::Position` is the authoritative game state. It owns the board, side to move, cached scores, exact position key, and incremental hash.
- `poe2::Board` is the low-level 7x7 occupancy representation. Prefer `Position` for game play because it also tracks turn order and scores.
- `poe2::Move` is the public move type. Today it wraps a `Square`, but callers should use `Move` at API boundaries so the protocol can grow without changing every caller.
- `poe2::GameResult` contains final scores and winner after a full board.

## Match Runner Usage

Use `poe2/move.hpp` for authoritative move submission.

```cpp
#include "poe2/move.hpp"

poe2::Position position;
const std::optional<poe2::Move> parsed = poe2::parse_move("c4");
if (!parsed.has_value()) {
  // Reject malformed engine output.
}

const poe2::MoveResult result = poe2::apply_move(position, *parsed);
if (!result.accepted) {
  // Reject the move. result.error contains the reason.
}
if (result.game_result.has_value()) {
  // The game ended on this move.
}
```

`apply_move()` validates the move, calls `Position::play()` for accepted moves, and returns a terminal result when the board becomes full.

## Move Coordinates

Text moves use two-character coordinates from `a1` through `g7`.

- File `a` maps to column `0`; file `g` maps to column `6`.
- Rank `1` maps to row `0`; rank `7` maps to row `6`.
- Parsing accepts uppercase files, so `C4` parses as `c4`.
- `format_move()` returns lowercase coordinates and returns an empty string for an invalid square.

## Move Errors

`validate_move()` and `apply_move()` use typed errors:

- `MoveError::kOutOfBounds`: the square is outside the 7x7 board.
- `MoveError::kGameOver`: the board is already full.
- `MoveError::kOccupied`: the square is already occupied.

`move_error_name()` returns stable snake-case names for logs and protocols.

## Engine Usage

Engines can use the same public move type, but hot search code can call the reversible position API directly.

```cpp
poe2::MoveUndo undo;
if (position.make_move(move.square, undo)) {
  // Search child node.
  position.unmake_move(undo);
}
```

Use `poe2/transposition_table.hpp` for search caching. The table stores exact `PositionKey` values and uses `Position::hash()` for fast bucket lookup when probing or storing a live `Position`.
`update_position_hash()` applies the reversible piece-and-side-to-move Zobrist transition used by
`Position`; applying it twice with the same player and square restores the original hash.

## Symmetry Helpers

Use `poe2/symmetry.hpp` when an engine wants to treat rotated or reflected boards as the same search state.

The symmetry API transforms only geometry:

- `transform_square(symmetry, square)` maps a move square into another orientation.
- `transform_bitboard(symmetry, bits)` maps occupied squares in one bitboard.
- `transform_position_key(symmetry, key)` maps both player bitboards and preserves side to move.
- `canonicalize_position_key(key)` transforms the key under all eight symmetries and returns the lexicographically smallest `(low, high)` key, plus the transform used and its inverse.

Canonicalization never swaps players.

### Incremental Symmetry Tracking

Searches that opt into symmetry can construct one `PositionSymmetryTracker` from the live key. It maintains both player bitboards and hashes in all eight orientations as moves are made and unmade.
`preview_move()` computes the child canonical view without changing the tracker:

```cpp
#include "poe2/symmetry.hpp"

poe2::PositionSymmetryTracker symmetry{position.key()};
const poe2::CanonicalPositionView child = symmetry.preview_move(move.square);

poe2::MoveUndo undo;
if (position.make_move(move.square, undo)) {
  if (symmetry.make_move(move.square)) {
    // child.key and child.hash are ready for the recursive search.
    symmetry.unmake_move(move.square);
  }
  position.unmake_move(undo);
}
```

`canonical_view()` returns the current key, hash, and live-to-canonical transform pair.
`stabilizer_mask()` identifies the transforms that leave the current colored position unchanged.
`transformed_move_orbit()` returns every move equivalent to a square under that stabilizer.
The compile-time `transformed_move_bits` table is available to searches that want to reuse a previously computed stabilizer mask.

### Transposition Table

`TranspositionTable` uses aligned two-way buckets. `capacity()` counts usable entry slots, while `storage_bytes()` reports the cache-line allocation. Keys remain authoritative: hashes select a bucket but are not stored in its packed entries.

Callers that already maintain the exact hash can avoid recomputation with the prehashed overloads:

```cpp
const poe2::CanonicalPositionView view = symmetry.canonical_view();
if (const std::optional<poe2::TranspositionEntry> hit = table.probe(view.key, view.hash)) {
  // Use the exact-key hit.
}

const bool accepted = table.store(view.key, view.hash, searched_value);
```

The overloads taking only a key recompute its hash. The `Position` overloads use the live, non-canonical key and its already-maintained hash. `store()` reports whether the replacement policy accepted the write.

Threads that search together call `store_shared()` and `probe_shared()`, which may run at the same time on one table and keep and replace entries as `store()` and `probe()` do. Each bucket has a sequence number that a writer makes odd while it writes the bucket: a probe that meets a write misses, and a store to a bucket another thread is writing is dropped (`SharedStore::kBusy`), so no thread reads half of one entry and half of another. Nothing else may use the table meanwhile, and `add_shared_insertions()` adds the entries they inserted to `size()` afterwards.

### Minimax Command Line

The minimax executable enables D4 symmetry, a 64 MiB transposition table, and the `pattern-gain` evaluator by default:

```bash
build/release/engines/minimax/poe2_minimax \
  [--hash-mb <size>] [--threads <n>] [--no-symmetry] \
  [--evaluator static|two-ply-closure|pattern-gain] [--net <file>]
build/release/engines/minimax/poe2_minimax --version [--hash-mb <size>] [--threads <n>] [--net <file>]
```

`--hash-mb 0` disables the table. `--no-symmetry` selects the separately compiled identity search path, so it does not construct or update a symmetry tracker.

`--threads <n>`, from 1 through 64 and 1 by default, has that many threads search each position together. The calling thread searches the first depth alone, which takes microseconds, and then starts the others, so that a very short search does not lose its first depth to starting them. Each thread then deepens on its own, and they divide the work in two ways. They share the table, so each uses the scores the others have stored. And at each node with at least three plies left, a thread puts off a move whose position another thread is searching at that moment, searches the node's other moves first, and then comes back to it, when its score is usually in the table (a simplified ABDADA; Weill, 1996). The first move of a node is never put off. The positions being searched are kept in a small shared set of hashes, and a mark that is lost or matched by another position changes only the order of moves. The calling thread alone reports and decides the result, so a result is called exact on the same terms as with one thread. On the development machine, four threads reach a depth of a timed search about 2.2 times as fast as one, and an exact result about 3 times as fast ([research log](research-log.md)). A search with a node limit runs on one thread whatever `--threads` says, so that it returns the same result every time; `nodes` in its reports counts that thread. A timed or depth-limited search on several threads can return a different move or score from one run to the next, and its `nodes` count the positions every thread searched. Threads need the table to share, so the engine refuses `--threads` above 1 with `--hash-mb 0`. The diagnostics line after each search ends with `threads <n> deferredmoves <n>`: the threads that searched it, and how many times one of them put off a move because another was searching it (always 0 on one thread). `SearchOptions::threads` is the same setting for programs that use `Search` directly, and the browser package's `createEngine({ threads })` sets it for its 7x7 searches ([wasm.md](wasm.md#threads)).

`static` is the normalized board score. `two-ply-closure` minimizes over the opponent's best reply after each candidate move, then applies the static score. `pattern-gain` adds the frozen line-pattern and marginal-gain-summary residual to that closure value, keeping scale-32 fixed-point scores inside search. It remains exact at terminal positions and with at most two empty squares.

`--net` loads the `pattern-gain` parameters from a net file instead of the net built into the engine; a file the engine cannot use stops it with the reason. `--version` prints the engine version, the net designs it supports, the name, ID, and SHA-256 of the net it would use, how it searches a node budget, the threads it would search with (`threads <n>`), and the bytes its table would take (`hash-bytes <bytes>`: the largest power of two of 64-byte buckets within `--hash-mb`, 0 without a table). The engine sends the same lines as `id` lines in its handshake. See [nets.md](nets.md).
