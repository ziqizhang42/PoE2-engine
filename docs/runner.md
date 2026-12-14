# Match Runner

`poe2_runner` is an authoritative match runner. It can run in manual mode for debugging, supervise one game between two external engine processes, or run a repeated series to compare two engines.

## Build

```bash
cmake --build --preset debug --target poe2_runner poe2_first_legal poe2_greedy poe2_random_legal
```

## Manual Mode

```bash
build/debug/runner/poe2_runner
```

Commands:

- `a1` through `g7`: submit a move.
- `state`: print ply, side to move, scores, and empty count.
- `help`: print command summary.
- `quit` or `exit`: stop the runner.

Example:

```text
commands: a1-g7, state, quit, help
state ply=0 side=p1 p1=0 p2=0 empty=49
a1
accepted a1
state ply=1 side=p2 p1=1 p2=0 empty=48
a1
rejected a1 occupied
```

## Authority Model

The runner's `Position` is authoritative. Engines should keep their own local positions for search and return proposed text moves. The runner parses and applies those moves to its own state, then accepts or rejects them.

## One-Game Match Mode

```bash
build/debug/runner/poe2_runner match \
  --p1 ./build/debug/engines/poe2_first_legal \
  --p2 ./build/debug/engines/poe2_first_legal \
  --timeout-ms 1000 \
  --go-depth 1
```

The runner starts each engine as a separate process, sends the current move history before every turn, asks the side to move for `go`, validates the returned move, and prints the final result.

Engines can use the `poe2_engine_stdio` helper library to handle this local stdin/stdout protocol. With that helper, an engine implements `poe2::engine::Engine`, stores any engine-specific configuration or state on that object, and returns a `poe2::engine::EngineResult` from `choose_move`.

The runner executable uses the `poe2_match_runner` library for process supervision and one-game match execution. The executable itself is intentionally kept as CLI glue.

Engine failures are treated as game outcomes:

- timeout before `bestmove`: opponent wins with reason `timeout`
- process closes before `bestmove`: opponent wins with reason `disconnected`
- malformed coordinate: opponent wins with reason `malformed_move`
- illegal coordinate: opponent wins with reason `illegal_move`

## Series Mode

Series mode uses one reusable process pair per worker, sends `newgame` before each game, alternates sides by default, and prints aggregate comparison stats.

```bash
build/debug/runner/poe2_runner series \
  --engine-one ./build/debug/engines/poe2_first_legal \
  --engine-two "./build/debug/engines/poe2_random_legal --seed 1" \
  --games 100 \
  --workers 4 \
  --timeout-ms 1000 \
  --go-movetime-ms 100 \
  --opening-book eval/openings/development-v2.txt \
  --shuffle-openings \
  --opening-seed 0 \
  --summary-only \
  --sequential-stop \
  --sequential-null 0 \
  --sequential-alt 20
```

Useful options:

- `--games <n>`: number of games to run.
- `--workers <n>`: number of games to process concurrently. Defaults to `1`; each worker starts one process for each engine.
- `--opening-book <path>`: start games after move prefixes from a text opening suite.
- `--shuffle-openings`: shuffle the opening suite once before the series starts.
- `--opening-seed <n>`: make the shuffled selection and ordering reproducible.
- `--go-depth <n>`: include `depth <n>` in every `go` command sent to engines.
- `--go-movetime-ms <ms>`: include `movetime <ms>` in every `go` command sent to engines.
- `--go-nodes <n>`: include `nodes <n>` in every `go` command sent to engines.
- `--handicap-half-points <n>`: play every game to Player 2's handicap of `n` half-points, 0 through
  1000, instead of the game's 14, 7 points (`match` takes it too). The engines are told it in each
  `position` command. A game is won by the side with more half-points once the handicap is added to
  Player 2's points, and with equal half-points it is a draw, which the result lines report as
  `winner=none` and which scores half a point. Through 0.17 the game's handicap was 11, which ruled
  out a draw. An engine that cannot play to a handicap refuses it, which ends the game as a protocol
  error. `minimax` plays the same moves at every handicap, since a handicap moves every line's
  margin alike, and reports its scores against the handicap; `mcts` searches for the chance of
  winning against it.
- `--fixed-sides`: keep engine one as player one for every game.
- `--summary-only`: suppress per-game result lines for larger local runs.
- `--verbose-games`: print the full one-game move/state log for every game.
- `--sequential-stop`: treat `--games` as the maximum game budget and stop early on `accept_alt` or `accept_null`.
- `--sequential-null <nelo>`: null normalized-Elo value for engine one. Defaults to `0`.
- `--sequential-alt <nelo>`: alternative normalized-Elo value for engine one. Defaults to `20`.
- `--sequential-alpha <p>`: false-positive risk for accepting the alternative. Defaults to `0.05`.
- `--sequential-beta <p>`: false-negative risk for accepting the null. Defaults to `0.05`.

The summary includes engine-one wins, engine-two wins, average plies, average scores, reason counts, normalized Elo, a paired normalized-Elo GSPRT report, and the anytime-valid betting confidence analysis. The betting analysis is diagnostic and does not control the GSPRT decision. The decision is `accept_alt`, `accept_null`, or `continue`; `continue` means the current sample is not decisive under the selected hypotheses and risk settings. Without `--sequential-stop`, the runner runs the requested budget and reports the decision at the end. With it, a boundary crossing stops the series early.

Decisions are directional for engine one. `accept_alt` crosses the upper GSPRT boundary in favor of `--sequential-alt`; `accept_null` crosses the lower boundary in favor of `--sequential-null`. Swap engine order to test the other engine.

When an opening book is provided, series mode never wraps around. It fails before starting if the requested games need more unique openings than the book contains. With alternating sides, each opening is used for the adjacent swapped-side game before advancing, and sequential stopping is checked only after the pair is complete.

With alternating sides, the statistical unit is the completed opening pair, not an individual game. Normal pairs contribute an engine-one score rate of `0`, `0.25`, `0.5`, `0.75`, or `1`: a game with no winner, a draw, scores half a point. Through 0.17 the game's handicap of 5.5 points ruled out draws, so only the first, middle, and last bins held pairs. Abnormal games and incomplete pairs are excluded from inference. With `--fixed-sides`, individual normal games remain the statistical units.

Parallel workers always execute a whole side-swapped pair as one work unit. Results are committed in opening order, regardless of which worker finishes first, and sequential stopping is evaluated after each committed pair. Once a boundary or invalid game stops the series, already-running later pairs are allowed to finish and are discarded; `games_discarded` reports that speculative work. No post-boundary result enters the analysis, and wasted work is limited to at most two games per other worker. For deterministic, isolated engines this produces the same cutoff prefix as a one-worker run. The runner does not interrupt an engine in the middle of a search.

Choose the worker count with resource headroom. A run starts `2 * workers` engine processes, wall-clock timeouts still include scheduling delays, and engines that use internal threads or a GPU can oversubscribe the machine.

## Eval Mode

Eval mode wraps series mode for saved engine comparisons:

```bash
NEW_BUILD=build/by-commit/NEW_BUILD_ID/release
build/release/runner/poe2_runner eval \
  --new-build "$NEW_BUILD" \
  --base BASE_BUILD_ID \
  --new-engine poe2_greedy \
  --base-engine poe2_random_legal \
  --base-engine-args '--seed 1' \
  --opening-book eval/openings/holdout-v2.txt \
  --shuffle-openings \
  --games 2000 \
  --workers 4 \
  --sequential-stop \
  --require-accept-alt
```

It writes `manifest.json`, `summary.json`, `games.csv`, `command.txt`, and `runner.log` under `build/eval/runs/`, and appends one summary row to `eval/results.csv` unless `--no-ledger` is passed.
Every eval run supplies both `--new-engine <name>` and `--base-engine <name>`. Use `--new-engine-args` or `--base-engine-args` for side-specific engine arguments.

`--new-net <file>` and `--base-net <file>` give a side a net file ([nets.md](nets.md)), passed to its engine as `--net`, so one engine build can play two nets. Before the first game, eval asks each engine for its identity in the protocol handshake and records it in the manifest and the ledger: its version and the name, ID, and SHA-256 of the net it plays. A side given a net must report that it loaded one, or eval stops before playing. A side without one plays its built-in net and records what it reports; an engine from before nets were files reports nothing, which leaves those fields empty.

The manifest also records the threads each engine searches with and the size of its table in bytes, as the engine reports them (`id threads` and `id hash-bytes`, [nets.md](nets.md)): `new_threads`, `new_hash_bytes`, `base_threads`, and `base_hash_bytes`. They are `null` for an engine from before 0.9.0, which reports neither. The ledger has no columns for them; its `new_engine_args` and `base_engine_args` hold the `--threads` and `--hash-mb` each side was given.

`--handicap-half-points <n>` plays the run to a handicap, as in series mode; without it eval plays
to the game's 7 points. The ledger's last column, `handicap_half_points`, records each run's; its
rows from before the column were all runs to 5.5 points, the game's handicap through 0.17, and the
runner and the training workflow fill in 11 for them the first time they append to an older ledger.
A balanced book is played only to the handicap it was balanced for, which its header names
(`# handicap_half_points=<n>`, 11 when it names none): eval and series refuse it at any other
([evaluation.md](evaluation.md#balanced-books)). A run to another handicap than 11 records
`handicap_half_points` in its manifest, its run ID ends with `__handicap_<n>`, and its command names
the option; a run to 11 writes none of these, as runs before 7 points did not. The derived opening
seed does not depend on the handicap, so runs of one pair of builds at several handicaps play the
same openings.

Eval mode requires an even game budget, alternating sides, a shuffled opening book, and enough unique openings. If `--opening-seed` is omitted, eval derives it from both build IDs, the opening-book digest, and the eval kind, and from the SHA-256 of each net file given. Any abnormal game invalidates the run immediately, writes partial artifacts, excludes that game from inference, and returns status `3`.

## Opening Generation

Generate the development and holdout corpus:

```bash
build/debug/runner/poe2_runner openings generate-corpus \
  --development-out eval/openings/development.txt \
  --holdout-out eval/openings/holdout.txt \
  --count 20000 \
  --plies 2,4,6,8,10,12,14 \
  --seed 20260816 \
  --max-score-gap 4
```

This includes the complete canonical two-ply stratum, generates deeper legal histories under the score-gap rule, deduplicates final colored positions under board symmetry, and deterministically balances every depth across the two outputs.

`openings fit-balance` and `openings generate-balanced` build books of openings that a fixed-node search predicts to be close to even; see [evaluation.md](evaluation.md#balanced-books).

The systematic generator remains available for reproducing the historical two-ply suite:

```bash
build/debug/runner/poe2_runner openings generate-systematic \
  --out eval/openings/systematic-2ply-v1.txt \
  --plies 2
```

Generate a random symmetry-deduplicated suite:

```bash
build/debug/runner/poe2_runner openings generate-random \
  --out eval/openings/fresh/random-6ply-2026-07.txt \
  --count 200 \
  --plies 6 \
  --seed 20260707 \
  --max-score-gap 4
```

## Engine Stdio Protocol

The initial protocol is intentionally small and text based.

Startup:

```text
poe2
isready
```

The engine should eventually reply:

```text
readyok
```

Before a move, the runner sends the full move history:

```text
position startpos handicap 14 moves a1 b1 c1
go
```

The engine replies:

```text
bestmove d1
```

Engines may print `info ...` lines. The runner ignores all lines until it sees a `bestmove` line or the timeout expires.

The runner names every game's handicap before the moves, as above, in half-points from 0 through
1000. A `position` command without one is a game to the standard handicap, 14 half-points (7
points). Through 0.17 it was 11 (5.5 points), and the runner left the handicap out of a game to 11.
The released engines, through 0.17.1, understand no handicap, so they cannot play in a later runner,
and a later engine in their runner plays to 7 points while the runner judges its games to 5.5. An
engine given a handicap it cannot play replies `info error unsupported_handicap <n>` and keeps its
previous position; a malformed one gets `info error malformed_handicap <text>`. The stdio helper's
engines accept only the standard handicap unless they say otherwise (`Engine::set_handicap`);
`minimax`, `mcts`, and the simple engines accept any.

Engines using the stdio helper can also accept optional `go` limits:

```text
go depth 5 movetime 1000 nodes 500000
```

All limits are optional. Engine implementations may ignore limits that do not apply to their algorithm. An engine given several limits stops at the first one it reaches. A `movetime` too long for an engine's clock to count, about 292 years or more, is a time limit that never runs out. `match` and `series` send only the limits they are given; `eval` sends `movetime 100` when it is given none.

The runner's `--timeout-ms` remains a hard supervision timeout. `--go-movetime-ms` is only a requested engine search limit and should usually be set lower than `--timeout-ms`.
