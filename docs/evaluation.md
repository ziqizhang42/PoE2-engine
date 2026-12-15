# Engine Evaluation

The evaluation workflow has three layers:

- Build exact engine artifacts by commit.
- Run gates that compare a new artifact against a baseline.
- Save match records for later Elo-style progress plots.

## Build Artifacts

Build a clean commit into a commit-specific release directory:

```bash
make git-test PRESET=release
```

The output path is ordered by commit count and abbreviated SHA:

```text
build/by-commit/BUILD_ID/release/
```

To build an older commit, switch to it from a clean tree, run `make git-test PRESET=release`, then switch back. The old artifact stays under `build/by-commit/`.

## Strength Gate

Use a strength gate when a change may affect move choice or search behavior:

```bash
make eval-gate BASE=BASE_BUILD_ID NEW_ENGINE=poe2_greedy BASE_ENGINE=poe2_greedy GAMES=2000
```

This target:

- requires a clean tree,
- builds and tests the current commit,
- runs the current engine as `engine_one` against the baseline,
- deterministically shuffles the holdout opening suite without replacement,
- preserves adjacent side-swapped pairs and checks evidence only after complete pairs,
- enables normalized-Elo GSPRT early stopping,
- appends one row to `eval/results.csv`,
- fails unless the sequential test reports `accept_alt`.

Default gate settings:

```text
BOOK=eval/openings/holdout-v3.txt
KIND=gate
GAMES=2000
WORKERS=1
SEQUENTIAL_NULL=0
SEQUENTIAL_ALT=20
SEQUENTIAL_ALPHA=0.05
SEQUENTIAL_BETA=0.05
GO_MOVETIME_MS=100
TIMEOUT_MS=1000
HANDICAP_HALF_POINTS=14
```

Gates and smoke runs play to the game's 7 points on the v3 books, which were balanced for it. Through 0.17 they played to 5.5 points on the v2 books, which are refused at any other handicap: a run on them passes `HANDICAP_HALF_POINTS=11` too ([Balanced Books](#balanced-books), [runner.md](runner.md#eval-mode)). The ledger records each run's handicap in its last column, `handicap_half_points`, and a result at one handicap cannot be compared with one at the other.

The gate uses a generalized sequential probability ratio test with normalized-Elo hypotheses. Each opening pair contributes one of five candidate score rates: `0`, `0.25`, `0.5`, `0.75`, or `1`; the quarter-score bins occur when one game of a pair is a draw, which a handicap of a whole number of points allows. `accept_alt` crosses the upper log-likelihood boundary, `accept_null` crosses the lower boundary, and `continue` means the game budget ended without either crossing. The existing anytime-valid betting confidence sequence and evidence against an even score are still reported, but they do not control the gate decision.

Adjust them at the command line:

```bash
make eval-gate BASE=BASE_BUILD_ID NEW_ENGINE=poe2_greedy BASE_ENGINE=poe2_greedy \
  GAMES=5000 WORKERS=8 GO_MOVETIME_MS=250 TIMEOUT_MS=1000 SEQUENTIAL_ALT=10
```

Every eval run names both engine binaries explicitly:

```bash
make eval-smoke BASE=build/by-commit/BASE_BUILD_ID/release \
  NEW_ENGINE=poe2_greedy \
  BASE_ENGINE=poe2_random_legal \
  BASE_ENGINE_ARGS='--seed 1' \
  SMOKE_GAMES=200
```

Override the game budget and search time directly when an experiment needs different settings:

```bash
make eval-gate \
  BASE=<baseline-build-id> \
  NEW_ENGINE=minimax/poe2_minimax \
  BASE_ENGINE=minimax/poe2_minimax \
  PRESET=release \
  GAMES=4000 \
  WORKERS=8 \
  GO_MOVETIME_MS=250 \
  SEQUENTIAL_ALT=10
```

The new build is always the current `HEAD` build, not the newest directory under `build/by-commit/`. Choose `BASE` explicitly; both engine names are required. `GAMES` must be even and cannot exceed twice the number of opening records. `OPENING_SEED=<n>` overrides the derived sampling seed when exact manual control is needed.

`poe2_minimax` searches on one thread with a 64 MiB table unless it is told otherwise. `eval-gate` and `eval-smoke` pass `NEW_ENGINE_ARGS` and `BASE_ENGINE_ARGS` to each side's engine, so give both sides the same `--threads` and `--hash-mb` unless they are what the match compares:

```bash
make eval-gate \
  BASE=<baseline-build-id> \
  NEW_ENGINE=minimax/poe2_minimax \
  BASE_ENGINE=minimax/poe2_minimax \
  PRESET=release \
  WORKERS=2 \
  NEW_ENGINE_ARGS='--threads 4 --hash-mb 256' \
  BASE_ENGINE_ARGS='--threads 4 --hash-mb 256'
```

Each worker runs two engines that take turns to search, so this match searches on 8 threads at once and holds four 256 MiB tables; keep `WORKERS` times the threads within the machine's physical cores. An engine from before 0.9.0 has no `--threads`. The ledger records the arguments in `new_engine_args` and `base_engine_args`, and the manifest what each engine reported. In the training workflow, `engine_threads` and `engine_hash_mb` set both sides of a gate or comparison at once ([training-workflow.md](training-workflow.md#threads-and-table-size)).

## MCTS Gates

A change to the MCTS engine ([mcts.md](mcts.md)) is gated against the MCTS before it with the settings of a minimax gate, and recorded with kind `mcts-gate`. Rows of kinds `gate` and `training-gate` are minimax's, and only they decide its champion; the current MCTS is the newest accepted `mcts-gate` row. `KIND` sets the kind `eval-gate` records:

```bash
make eval-gate KIND=mcts-gate PRESET=release WORKERS=6 \
  BASE=<base-build-id> \
  NEW_ENGINE=mcts/poe2_mcts BASE_ENGINE=mcts/poe2_mcts
```

A change of settings is gated on one build, with different engine arguments for the two sides, which the row records in `new_engine_args` and `base_engine_args`: `BASE` is then the build ID of `HEAD`, which `eval-gate` builds first, and `NEW_ENGINE_ARGS='--puct 1.5'` gives the new side its setting. Since 0.17.0 `poe2_mcts` searches by PUCT with its built-in net by default, and before it by UCB1 with random playouts; `--selection ucb1 --value playout` gives a newer build the old default.

The derived opening seed does not depend on the engine arguments, so every `mcts-gate` between two sides of one build plays the same openings in the same order.

A gate of an MCTS training run ([mcts-training.md](mcts-training.md)) is recorded with kind `mcts-training-gate`, by `poe2-train promote-gate`. It plays a trained net against its parent's net, or against MCTS with random playouts, on one build, and like `mcts-gate` it decides nothing for minimax. It does not change the current MCTS either, which is the newest accepted `mcts-gate` row.

## Release Comparison

When a release holds more than one gated change, each gate compares one step with the step before it and none compares the release with the previous release. One fixed-length match does, recorded in the ledger with kind `comparison`:

```bash
NEW=build/by-commit/NEW_BUILD_ID/release
"$NEW/runner/poe2_runner" eval \
  --new-build "$NEW" \
  --base PREVIOUS_RELEASE_BUILD_ID \
  --new-engine minimax/poe2_minimax \
  --base-engine minimax/poe2_minimax \
  --preset release \
  --kind comparison \
  --opening-book eval/openings/holdout-v3.txt \
  --shuffle-openings \
  --games 2000 \
  --workers 6 \
  --timeout-ms 1000 \
  --go-movetime-ms 100
```

Without `--sequential-stop` every game is played. A comparison describes a difference and decides nothing: the champion is the newest accepted row of kind `gate` or `training-gate`, whatever a comparison row says.

## Opening Suites

Each corpus is divided into a development book and a holdout book. `eval-smoke` uses the development book and `eval-gate` the holdout book of the balanced corpus for 7 points ([Balanced Books](#balanced-books)):

```text
eval/openings/development-v3.txt
eval/openings/holdout-v3.txt
```

The balanced corpus for 5.5 points, the default through 0.17, stays committed. Every gate and comparison up to 0.18.0 used it, and the training recipes from before then name it:

```text
eval/openings/development-v2.txt
eval/openings/holdout-v2.txt
```

The rule-generated corpus stays committed. Results recorded up to 2026-11-18 used it, and `run1`'s recipe names it:

```text
eval/openings/development.txt
eval/openings/holdout.txt
```

A score on one corpus cannot be compared with a score on another: the same difference between two engines shows as about twice the normalized Elo on the balanced books as on the rule-generated ones, and the v2 and v3 books are played to different handicaps. Every row of `eval/results.csv` names its book and the book's digest, and every row of `models/index.csv` and `models/comparisons.csv` names its book.

Regenerate both rule-generated books atomically with:

```bash
build/debug/runner/poe2_runner openings generate-corpus \
  --development-out eval/openings/development.txt \
  --holdout-out eval/openings/holdout.txt \
  --count 20000 \
  --plies 2,4,6,8,10,12,14 \
  --seed 20260816 \
  --max-score-gap 4
```

The legacy systematic book remains committed for reproducing historical evaluations:

```bash
build/debug/runner/poe2_runner openings generate-systematic \
  --out eval/openings/systematic-2ply-v1.txt \
  --plies 2
```

For evaluation runs, one opening is selected for each adjacent side-swapped pair. Selection is a deterministic shuffle without replacement. The default seed is derived from the candidate build ID, baseline build ID, book digest, and eval kind, and from the SHA-256 of any net file a side plays, so the same matchup is replayable while a different candidate receives a different ordering.

`BASE` can be a build id, a build directory, or an engine binary:

```bash
make eval-gate BASE=BASE_BUILD_ID NEW_ENGINE=poe2_greedy BASE_ENGINE=poe2_greedy
make eval-gate BASE=build/by-commit/BASE_BUILD_ID/release NEW_ENGINE=poe2_greedy BASE_ENGINE=poe2_greedy
make eval-gate BASE=build/by-commit/BASE_BUILD_ID/release/engines/poe2_greedy NEW_ENGINE=poe2_greedy BASE_ENGINE=poe2_greedy
```

### Balanced Books

In the rule-generated books the opening often decides the game: the first player's mean final lead varies by about 8.6 points from one opening to another, so in matches between two close engines only about 7% of side-swapped pairs are won twice by the same engine. The other pairs say nothing about which engine is stronger. The balanced books keep only openings that a fixed-node search predicts to be close to even at the handicap they are played to:

```text
eval/openings/development-v3.txt
eval/openings/holdout-v3.txt
eval/openings/balance-correction-v3.txt
```

The v3 books are balanced for 7 points, the game's handicap, and are the default books of `eval-gate` and `eval-smoke` since 0.18.0. The v2 books, `development-v2.txt`, `holdout-v2.txt`, and `balance-correction-v2.txt`, are balanced for 5.5 points, the game's handicap through 0.17; they were those defaults until then and remain the books of training recipes that name none. A book's header names its handicap (`# handicap_half_points=14`; a balanced book without the line, as the v2 books, is for 11), and eval and series refuse to play it to another ([runner.md](runner.md#eval-mode)). The gate's alternative stays at 20 normalized Elo, which on the v2 books was a difference about half as large as on the rule-generated ones: a gate accepted a real improvement about 2.3 times sooner, took as long as before to reject a change with no effect, and passed smaller gains. `SEQUENTIAL_ALT=40` was the same real difference as 20 on the rule-generated books. On the v3 books 20 is about the same real difference as on the v2 books ([research log](research-log.md), 2026-12-15).

`poe2_runner openings generate-balanced` builds both books:

1. Candidates are every 2-ply position and, for each deeper length, lines from the sources `--sources` names, each drawn from a stream of its own seeded by `--seed` and the length:
   - `random` (the default, and the v2 books' only source): random legal lines under the score-gap rule of the rule corpus.
   - `plausible`: lines an engine might play. At each ply the engine searches every distinct move (moves that turn or mirror into each other once) for `--plausible-nodes` nodes (10,000), after clearing its table at the line's start, and the line plays a move drawn uniformly from the best `--plausible-moves` (4) whose scores are within `--plausible-window` points (2) of the best. The score-gap rule applies to the finished line. Lines are drawn in batches until the length's quota is filled or 1,000 lines in a row add no new position: at 4 plies there are only about 113 plausible positions.

   Positions equal under the 8 board symmetries are one position, within each book, across the two, and across the sources.
2. Each candidate is searched by the engine for a fixed node budget, after `newgame` so the table starts empty. The score, in half-points from the side to move, includes the handicap the correction was fitted at, which the books are then balanced for.
3. A per-length line, lead = intercept + slope × points, maps the score to the first player's expected final lead after the handicap. For the v2 books, searched by v0.3.2 with `run1/g002`, the raw search over-rated the first player by about 3 points at 2 to 6 plies and about 1 point at 8 to 14, and without the line the kept openings would have been won by the first player only about 28% of the time. For the v3 books, searched with `run2/g000`, it hardly does: the intercepts are within 0.3 points of 0 and the slopes 0.90 to 0.97.
4. A candidate passes when the predicted lead is below `--threshold` points in size (default 2). Each book keeps every passing 2-ply opening, of which there are only about 60, and at each deeper length the first `--per-length` passing openings, shared evenly among the sources, in stream order. Plausible lines are drawn first, and random lines make up whatever share they leave unfilled. The header gives each length's count of openings and candidates by source, and each opening line ends with its source.
5. An opening that is in a previous book (`--previous-development` and `--previous-holdout`, each as often as needed) stays on that book's side, so a new holdout book has no position a development book exposed to tuning, and a new development book has none from a holdout book. Every 2-ply position is in one of the rule-generated books, so 2-ply openings keep their old side. Other openings are split by a hash of the seed and the position.

The correction comes from match results. `poe2_runner openings fit-balance` reads the `games.csv` of each finished run, takes each opening's mean final lead over its normal games, searches the opening the same way, and fits the line for each length by least squares. The runs must all be played to one handicap, which the correction records (as `handicap_half_points` when it is not 11) and searches at. It writes the constants together with the engine version, the net, how the engine searches a node budget ([nets.md](nets.md)), the node budget, and the table size, since the constants only hold for that search; `generate-balanced` takes the node budget, table size, and handicap from the file and refuses an engine that plays another net or searches a node budget another way. Both commands give the same output for any `--workers`.

`poe2_runner openings generate-candidates` writes the openings to play for a correction: every 2-ply position and `--per-length` unfiltered lines at each deeper length, shared among `--sources` (`random,plausible` by default) as in a balanced book, each line ending with its source.

`fit-balance` also checks the rule on openings it did not fit: it fits on half of the openings, split by position hash, and reports on the other half the bias of the corrected prediction by length, the share of openings kept, the share of outright pairs on kept and on all openings, and how often the first player won on kept openings. The file records this check.

- `balance-correction-v2.txt` was fitted on 18 matches on `development.txt` (40,998 games, 8,451 openings) between v0.3.2 builds playing `run1/g002` at 100 ms a move: the rule kept 20.4% of held-out openings, outright pairs were 27.2% on kept openings against 7.8% on all, and the first player won 48.9% of games on kept openings.
- `balance-correction-v3.txt` was fitted on one match of the minimax of 0.17.1 (`run2/g000`) against itself, to 7 points at 600,000 nodes a move, about the nodes of a 100 ms move, on 6,315 candidates of `generate-candidates` (seed 20261214, 1,000 lines a length from 4 to 14 plies, half of each source, and the 315 2-ply openings): 12,630 games. A fixed node count makes the games the same on any machine and under any load, and so the two games of a pair are one game played twice, which makes the check's share of outright pairs 0. The rule kept 42.7% of held-out openings, its bias was +0.06 points (standard error 0.03), and the first player scored 53.5% on kept openings (41.6% wins and 23.8% draws). Plausible lines passed far more often than random ones (74% against 21%) and ended in more draws (17 to 24% against 3 to 6%); the line predicted their leads 0.14 points too low and random lines' 0.11 too high ([research log](research-log.md), 2026-12-14).

Each book's header records the seed, the sources and the plausible lines' settings when there are plausible lines, the engine version and net the correction was fitted with, how that engine searched a node budget when it is not the first way, the handicap when it is not 11, the node budget, the table size, the correction file with its digest and constants, the threshold, the quota, the previous books with their digests, and for each length the number of openings kept, of candidates searched, and of openings inherited from a previous book. Each opening line ends with its search score and predicted lead as a comment, and its source when the book has plausible lines.

Regenerate the v3 books byte for byte from the root of a checkout of the `v0.18.0` tag (about 13 minutes with 12 workers; the correction's and previous books' paths are recorded as given, so use these):

```bash
cmake --preset release && cmake --build --preset release
build/release/runner/poe2_runner openings generate-balanced \
  --development-out eval/openings/development-v3.txt \
  --holdout-out eval/openings/holdout-v3.txt \
  --correction eval/openings/balance-correction-v3.txt \
  --engine build/release/engines/minimax/poe2_minimax \
  --plies 2,4,6,8,10,12,14 \
  --per-length 660 \
  --threshold 2 \
  --max-score-gap 4 \
  --seed 20261215 \
  --sources random,plausible \
  --previous-development eval/openings/development.txt \
  --previous-development eval/openings/development-v2.txt \
  --previous-holdout eval/openings/holdout.txt \
  --previous-holdout eval/openings/holdout-v2.txt \
  --workers 12
```

The v3 correction's games were played on these openings, from the same checkout:

```bash
build/release/runner/poe2_runner openings generate-candidates \
  --out fit-candidates.txt \
  --engine build/release/engines/minimax/poe2_minimax \
  --plies 2,4,6,8,10,12,14 \
  --per-length 1000 \
  --max-score-gap 4 \
  --seed 20261214 \
  --workers 12
build/release/runner/poe2_runner eval \
  --new-build build/release --base build/release \
  --new-engine minimax/poe2_minimax --base-engine minimax/poe2_minimax \
  --opening-book fit-candidates.txt --shuffle-openings --games 12630 \
  --workers 12 --go-nodes 600000 --timeout-ms 10000 \
  --handicap-half-points 14 --kind balance-fit --no-ledger
```

Regenerate the v2 books byte for byte from the root of a checkout of the `v0.4.0` tag (about 3 minutes with 8 workers):

```bash
cmake --preset release && cmake --build --preset release
build/release/runner/poe2_runner openings generate-balanced \
  --development-out eval/openings/development-v2.txt \
  --holdout-out eval/openings/holdout-v2.txt \
  --correction eval/openings/balance-correction-v2.txt \
  --engine build/release/engines/minimax/poe2_minimax \
  --plies 2,4,6,8,10,12,14 \
  --per-length 657 \
  --threshold 2 \
  --max-score-gap 4 \
  --seed 20261118 \
  --previous-development eval/openings/development.txt \
  --previous-holdout eval/openings/holdout.txt \
  --workers 8
```

The v2 correction needs an engine whose fixed-node search matches v0.3.2 with `run1/g002`; v0.4.0 is the last release whose search does, and the command refuses later builds for it. The v3 correction needs an engine that plays `run2/g000` and searches a node budget the second way, as 0.18.0 does. The books stay in use as they are: a gate reads the file and never regenerates it. Refit the correction from finished matches on candidate openings, for example when the champion's net changes, and give the new correction and books new names so earlier results stay comparable:

```bash
build/release/runner/poe2_runner openings fit-balance \
  --run build/eval/runs/<run> --run build/eval/runs/<another run> \
  --engine build/release/engines/minimax/poe2_minimax \
  --nodes 200000 \
  --hash-mb 16 \
  --workers 8 \
  --out eval/openings/balance-correction-v4.txt
```

`--run` accepts only directories with a `summary.json`, so unfinished runs are not read. Only lengths with at least `--min-openings` fitted openings (default 30) get constants.

## Saved Runs

Every evaluation run is saved under:

```text
build/eval/runs/<timestamp>__<new-id>__<new-engine>__vs__<base-id>__<base-engine>[__args-hashes][__newnet_<net ID>][__basenet_<net ID>]/
```

A name longer than 200 bytes keeps its first 182 bytes and ends in `__` and a 16-hex-digit digest of the full name, so it stays unique; the manifest records every part in full.

Each run contains:

```text
manifest.json
command.txt
runner.log
summary.json
games.csv
ledger-row.csv
```

`ledger-row.csv` is a self-contained header and row for this run. It is retained even with
`--no-ledger`, so a separately authenticated workflow can deliberately promote the result later.

The committed master ledger is:

```text
eval/results.csv
```

It stores one summary row per evaluation run. Keep the raw logs in `build/eval/runs/`; they are intentionally not committed. Each row records both artifact identities as `new_id + new_engine + new_engine_args` and `base_id + base_engine + base_engine_args`, and each side's engine and net as reported by the engine: `new_engine_version`, `new_net_name`, `new_net_id`, `new_net_sha256`, and the same four for `base`. A side that played a net file (`--new-net` or `--base-net`, see [runner.md](runner.md#eval-mode)) has its file named in the manifest and the run ID. Rows from before engines reported their nets leave these columns empty; the runner and the training workflow add the empty columns to an older ledger the first time they append to it. The last column, `handicap_half_points`, is the handicap the run was played to; rows from before it were all played to 5.5 points and get 11 the same way. Each side's threads and table size are in its engine arguments, `--threads` and `--hash-mb` (without them, `poe2_minimax` searches on one thread with a 64 MiB table), and the manifest also records what each engine reported: `new_threads`, `new_hash_bytes`, `base_threads`, and `base_hash_bytes`, `null` for an engine from before 0.9.0.

Native evaluation and workflow promotion serialize master-ledger updates through the same persistent `<ledger>.lock` sidecar and append-mode write protocol, so concurrent writers cannot overwrite or interleave rows.

Every ledger row includes validity, sampling identity, the analysis version, statistical unit, pair-score counts, normalized-Elo estimate, GSPRT LLR and boundaries, betting diagnostics, and the final decision. Historical rows remain in their original order and are classified with their legacy model and score-rate units; unavailable fields remain blank. `summary.json` contains the complete analysis report, `manifest.json` records the resolved opening seed and book digest, and `games.csv` remains the raw source of truth.

The run command, ledger, manifest, summary, and runner log also record the requested and actual worker counts. The summary and ledger report games completed speculatively and discarded after a cutoff or invalid result. Parallel results are committed in opening order, so speculative results never enter the sequential test; deterministic, isolated engines retain the same cutoff prefix as a one-worker run. Each worker owns two engine processes.

Any timeout, disconnect, malformed or illegal move, protocol error, or startup failure immediately makes an eval run invalid. The partial artifacts and ledger row are still written, the abnormal game is excluded from statistical inference, and eval exits with status `3`. A valid gate that accepts the null or reaches its cap undecided exits with status `2`.

## Direct Runner Usage

The Make targets call `poe2_runner eval`, but the runner can also be used directly:

```bash
NEW_BUILD=build/by-commit/NEW_BUILD_ID/release
"$NEW_BUILD/runner/poe2_runner" eval \
  --new-build "$NEW_BUILD" \
  --base BASE_BUILD_ID \
  --new-engine poe2_greedy \
  --base-engine poe2_random_legal \
  --base-engine-args '--seed 1' \
  --opening-book eval/openings/holdout-v3.txt \
  --shuffle-openings \
  --games 2000 \
  --workers 8 \
  --go-movetime-ms 100 \
  --timeout-ms 1000 \
  --sequential-stop \
  --sequential-null 0 \
  --sequential-alt 20 \
  --require-accept-alt
```

Use `--no-ledger` for throwaway local tests that should not append to `eval/results.csv`.

`eval` asks for 100 ms a move only when it is given no search limit. Any of `--go-depth`, `--go-movetime-ms` and `--go-nodes` replaces that default, so `--go-nodes 500000` alone plays every move to that node count with no time limit. Several limits may be given together, and an engine stops at the first one it reaches. `--timeout-ms` (1000 by default) is separate: a move that takes longer ends the game as a timeout and makes the run invalid, so raise it for a match by depth or nodes whose searches can run long.
