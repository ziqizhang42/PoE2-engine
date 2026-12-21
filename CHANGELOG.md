# Changelog

## 0.26.0 - 2026-12-21 · net run4/g000 · mcts net mcts12/g000

Native and browser minimax now use `run4/g000` (`f26a812e337c`,
`pattern-gain-v4`) by default. In the [native gate](eval/results.csv)
against `run3/g000`, it scored **52.52%** in 754 games, with 309 wins,
174 draws and 271 losses. Both nets played both colors on `holdout-v3`
at 7 points, 100 ms per move, one thread and 64 MiB per engine. The
previous net remains available in the browser package.

V4 ranks empty squares twice. The first ranking measures immediate gain.
The [second ranking](docs/nets.md#the-second-ranking-of-pattern-gain-v4)
also accounts for lines through each square that could still score.
With one thread and 64 MiB in 0.26.0, V4 searched about 10% fewer nodes
per second than V3 natively and 13% fewer in Chromium 151 on the
[test positions](docs/research-log.md#2026-12-21--do-both-rankings-beat-the-champion-at-equal-time).
The timed gate includes the native cost.

Minimax training derives both rankings from existing feature files.
In noisy-search games, the generator can now sample each of the first
eight moves from up to five ranked lines. Training can also split data
by board position, keeping rotations and reflections together. Existing
recipes keep their original sampling and splits.

## 0.25.0 - 2026-12-20 · net run3/g000 · mcts net mcts12/g000

Native and browser minimax now use `run3/g000` (`459a091a65d0`,
`pattern-gain-v3`) by default. The previous net, `run2/g000`, remains
available in the browser package. With the same search on both sides,
the new net scored **54.11%** against it in a [426-game gate](eval/results.csv)
on `holdout-v3` at 7 points and 100 ms per move.

Against 0.24.0, **native minimax scored 60.825% (+126.3 normalized Elo)**
in the [2,000-game release comparison](eval/results.csv), with 1,016 wins,
401 draws and 583 losses. In Chromium 151 the new package scored **61.28%**
in 164 games before the sequential test stopped. Both matches used one
thread, 64 MiB, 100 ms per move and both colors on shuffled `holdout-v3`
at 7 points.

The evaluator counts open segments for each player and adds their
contributions to the same 16 units as in v2. Native and browser engines
precompute those contributions when loading a v3 net. Training supports
v3 and can verify the teacher of an imported dataset against an archived net.

Minimax now gives priority to squares that can build or block long
lines. Timed and node-limited searches, including teacher searches,
try up to four replies with one ply left and eight with two. Explicit
depths and exact verification still search every move at full depth
until cutoff. Minimax checks for a stop as soon as a progress callback
returns.

The engine reports `node-search 3`. Fixed-node results can change with
the same net. Existing opening books remain playable. Generating new
balanced books with this search requires a new correction.

Minimax skips redundant move ordering and symmetry checks and avoids
updating the board when a cached result settles a node. On CPUs with
AVX-512 VBMI and BW it can score open lines for many moves at once.

On the two [Chromium test positions](docs/research-log.md#2026-12-20--how-much-did-0250-gain-over-0240),
one thread with 64 MiB reached depth 14 in one second, up from 12.
Two million nodes took 13% and 4% longer and reached depth 13, up from 11.

## 0.24.0 - 2026-12-20 · net run2/g000 · mcts net mcts12/g000

Native and browser MCTS now use `mcts12/g000` (`7885f4e8b277`, `mcts-v5`) by default.
The previous net, `mcts9/g000`, is still available in the browser package's `mctsNets`.
Minimax remains the browser's default search.

Against 0.23.0, **native MCTS scored 52.45% (+66.2 normalized Elo)** in the
[2,000-game release comparison](eval/results.csv), with 779 wins, 681 losses and
540 draws. In Chromium 151 the candidate scored **52.87%** against 0.23.0 in
348 games. With the same new search on both sides, it scored **51.18%** against
`mcts9/g000` in 2,000 games. All three matches used one thread, 100 ms per move
and both colors on shuffled `holdout-v3` at 7 points. The first Chromium test
stopped early. See the [research log](docs/research-log.md) for confidence
intervals and testing conditions.

The new default trades some simulations for playing strength. In one-second
searches on one thread after `d4 c3` and after ten stones, it ran 11% and
40% fewer simulations natively, and 4% and 40% fewer in Chromium 151. Both
strength comparisons against 0.23.0 include the cost of searching with the
new net.

### MCTS search

- Native and browser PUCT now use a policy temperature of 1.25 and a first-play reduction
  of 0.3 with `mcts-v4` and `mcts-v5`, including the built-in net. Earlier designs keep
  1 and 0.2. `poe2_mcts` accepts `--policy-temperature` to adjust how strongly it favors
  the network's preferred moves. Training self-play keeps the original priors.
- PUCT in `poe2_mcts` and the browser package now chooses the move with the highest mean
  result for the mover minus `1 / sqrt(visits)`. The chosen move comes first in analysis,
  followed by the other moves in visit order. UCB1 and training self-play still use visits.
- PUCT finds the positions to keep between turns faster. On one thread it also stores shorter
  move lists until a search needs more moves. These speedups preserve the search statistics
  at fixed visits and memory, including when the graph fills and is pruned.
- Fixed two C++ PUCT reuse bugs. Continuing `search_explored` with `search` at the same root
  could attach a move to another move's child and visits or skip a move that exploration had
  tried out of order. Self-play and ordinary matches avoid this sequence.

### MCTS nets and training

- Added training and native and browser inference for [`mcts-v5`](docs/mcts.md#mcts-v5).
  Eight additional policy units combine a move's local features with those of other legal
  moves on the same row, column or diagonals. This adds 528 parameters. The value
  architecture is unchanged.
- [`mcts12/g000`](training/minimax/recipes/mcts12.toml) gives each distinct training
  position equal weight in both heads. Its native gate against `mcts9/g000` with the
  same search settings scored 51.60% in 500 games (+49.7 normalized Elo, 100 ms per
  move, shuffled `holdout-v3` at 7 points).
- Recipes can give each distinct position equal weight in value training from
  `mcts-v3` onward and in policy training from `mcts-v4` onward. With a residual policy
  they can also freeze the parent's value tables. PUCT's policy temperature and first-play
  reduction can be set for matches separately from self-play.

## 0.23.0 - 2026-12-18 · net run2/g000 · mcts net mcts9/g000

PUCT (`poe2_mcts` and the browser package's `search: "mcts"` with `evaluator: "policy-value"`) now ships `mcts9/g000` (`6b77175860a9`), the first built-in net of the new `mcts-v4` exact-integer policy-residual design, and fixes an intermittent race in threaded PUCT backups. In its `mcts-training-gate` against `mcts5/g002` on shuffled `holdout-v3` at 7 points and 100 ms a move (one thread each), `mcts9/g000` scored **52.5%** (`149-130-97`, 376 games, 95% confidence sequence 50.3% to 55.0%, normalized Elo **+63**, `accept_alt`). Minimax, MCTS with random playouts, and earlier MCTS nets are unchanged, return 0.22.0's results, and search as fast natively and in Chromium 151 (Chromium minimax 0.986 to 1.000, random playouts 1.000, `mcts2/g000` 1.000 to 1.022); default PUCT with `mcts9/g000` searches 1.02 to 1.34 times 0.22.0's simulations a second on one thread natively (0.94 to 1.47 in Chromium 151) and 1.00 to 1.09 on four threads natively (1.00 to 1.24 in Chromium 151) ([research log](docs/research-log.md), 2026-12-18).

### MCTS engine

- Built-in MCTS net updated from `mcts5/g002` (`27d65796ad15`, `mcts-v3`) to `mcts9/g000`
  (`6b77175860a9`, `mcts-v4`), and added at the top of the browser package's `mctsNets`.
- A new MCTS net design, `mcts-v4`: `mcts-v3`'s value and linear policy, plus a policy residual of
  one layer of 32 SCReLU units over each move's marked line patterns (int8 rows of 32, one per
  marked pattern), its square class and phase, its two gains capped at 64, and a context from the
  value net's 64 first-layer activations; 179,721 weights, ~252 KB. Its pre-activations are proven
  to fit 16 bits for any net the engine accepts, and AVX2, SSE2, WebAssembly `simd128`, portable
  C++, and Python give bit-for-bit identical integers ([docs/mcts.md](docs/mcts.md#mcts-v4)). MCTS
  recipes and `poe2_training.mcts_training` train it (`design = "mcts-v4"`,
  [docs/mcts-training.md](docs/mcts-training.md)). Searches with the earlier designs return the
  same results at the same speed, and minimax is unchanged; `poe2_mcts_infer` now evaluates each
  design in a function of its own, which takes `mcts-v0` to `mcts-v3` between 4% less and 1% more
  time a position.
- PUCT on threads (`poe2_mcts --threads`) could leave an edge's win sum one result behind its
  child's: when the child's sum dipped and came back, the thread that brought it back found the
  edge already equal and did not write it, and a thread that had read the dip then stored it.
  The graph check of the threaded tests caught it in about one run in fifteen, and it stopped
  `mcts8`'s first gate at its build's tests. A thread that writes an edge now reads the child
  again and writes until the two agree; the test passed 1,000 runs in a row. One thread searches
  as before (gates, self-play, and the browser package), four threads as fast, and two threads
  about 1% slower.

### MCTS self-play and training

- `poe2_mcts_data` gains KataGo-style self-play settings, each off by default and named in a
  corpus's settings only when on, so corpora, commands, and the fingerprints of the earlier recipes
  are unchanged and a game stays the same for any workers and chunking
  ([docs/mcts-data.md](docs/mcts-data.md)):
  - a handicap core: a share of games draws its handicap from a range within the handicaps, the
    rest from outside it (`--handicap-core-percent`, `--handicap-core-min-half-points`,
    `--handicap-core-max-half-points`);
  - an engines' start mix (`--start-mix engines`): a game's start plies are played by fast
    searches of the self-play net (80%), minimax with its built-in net (7.5%), its `pattern-gain`
    evaluation (5%), UCB1 with random playouts (5%), or random moves (2.5%);
  - playout caps (`--fast-simulations` and its chances): only full searches are recorded, mostly
    in close positions, and a fast search's move has its own temperature (`--fast-temperature`);
  - root exploration of full searches with PUCT: Dirichlet noise (`--root-noise-weight`,
    `--root-noise-alpha`), forced playouts with policy target pruning (`--forced-playouts`), and a
    first-play reduction of the root's own (`--root-first-play-reduction`). The noise never
    changes the priors the graph keeps;
  - the engines' start mix's weights (`--start-source-weights`), and its self-play search's
    simulations, temperature, root noise, and root first-play reduction
    (`--start-search-simulations`, where 0 draws from the net's policy,
    `--start-search-temperature`, `--start-search-noise-weight`,
    `--start-search-first-play-reduction`);
  - full searches' moves drawn from their raw visits while the record keeps the pruned ones
    (`--move-visits raw`), and a temperature for the moves after `--temperature-plies`, decaying
    to its floor with a half-life (`--late-temperature`, `--late-temperature-halflife`, and
    `--late-temperature-positions close` to keep decided positions on their most-visited move), so
    that games that meet need not stay together.
- MCTS recipes take the same settings under `[defaults.selfplay]`
  ([docs/mcts-training.md](docs/mcts-training.md#recipes)).
- `mcts-v3` and `mcts-v4` training accepts `--value-root-weight` (`value_root_weight` under
  `[defaults.training]`, 0 by default) to blend each position's teacher `root_value` with its
  game outcome `(1 - w) * result + w * root_value` during value training.

## 0.22.0 - 2026-12-17 · net run2/g000 · mcts net mcts5/g002

PUCT (`poe2_mcts` and the browser package's `search: "mcts"` with `evaluator: "policy-value"`) now defaults to a first-play reduction of 0.2 and ships `mcts5/g002` (`27d65796ad15`), the first built-in net of the new `mcts-v3` exact-integer NNUE value design. In its 2,000-game release comparison against 0.21.0 on shuffled `holdout-v3` at 7 points and 100 ms a move (one thread each), it scored **61.5%** (`968-508-524`, 95% confidence sequence 59.8% to 63.4%, normalized Elo **+162**, `accept_alt`; 1,000 pairs: `104` W–W, `268` W–D, `612` split/draw, `16` L–D, `0` L–L). On `development-v3` (200 games, 7 points, 100 ms a move), it scored **67.8%** (`117-46-37`, +232 normalized Elo, `53-0` in pairs) against minimax with `run2/g000` (where 0.21.0 scored 62.0%) and **83.5%** (+417 normalized Elo) against UCB1 with random playouts. Minimax and MCTS with random playouts are unchanged, return 0.21.0's results, and search as fast natively and in Chromium 151 (Chromium minimax 0.988 to 1.000, random playouts 1.000); default PUCT with `mcts5/g002` and 0.2 reduction searches 1.05 to 1.27 times 0.21.0's simulations a second on one thread natively (1.08 to 1.15 in Chromium 151) and 1.03 to 1.13 on four threads natively (1.06 to 1.10 in Chromium 151) ([research log](docs/research-log.md), 2026-12-16 and 2026-12-17).

### MCTS engine

- `--first-play-reduction` is 0.2 by default (0 through 0.21.0), and `--puct` stays 1, which a
  screen of both constants against 0.21.0's settings found best ([docs/mcts.md](docs/mcts.md#puct)).
  In its `mcts-gate` against 0.21.0 on shuffled `holdout-v3` at 7 points and 100 ms a move, it
  scored 53.1% (`168-141-123`, 432 games, 95% interval 50.2% to 56.2%, normalized Elo +55,
  `accept_alt`). A larger reduction did as well with `mcts4/g000` but collapsed the search with
  `mcts2/g000`, whose priors are worse (0.4 scored 25.5% with it), so 0.2 is the largest that held
  up with all nets the package ships.
- Self-play (`poe2_mcts_data`) still searches with no reduction unless given one, so the MCTS
  recipes' commands and fingerprints are unchanged. A recipe's `first_play_reduction` of 0 is not
  passed to the tools, so a generation's candidate searches and gate after 0.21.0 search with 0.2
  while its self-play searches with none ([docs/mcts-training.md](docs/mcts-training.md)).
- A new MCTS net design, `mcts-v3`: `mcts-v2`'s policy with an exact-integer NNUE value head
  (16-dim line-pattern embeddings summed over the 36 scoring lines, 19 gain summaries, 12 ranking
  features, 3 clamped margin bands, a `50 → 64 → 32 → 1` SCReLU MLP with per-ply first-layer bias,
  and a non-negative linear margin skip; 61,001 weights, ~128 KB). AVX2, SSE4.1, WebAssembly
  `simd128`, portable C++, and Python give bit-for-bit identical integers; native inference takes
  309 ns a position against 204 ns for `mcts-v2` ([docs/mcts.md](docs/mcts.md#mcts-v3)). Earlier
  MCTS designs and minimax are unchanged.
- `mcts5/g002` (`27d65796ad15`, `mcts-v3`) replaces `mcts4/g000` (`245f1b2e9421`, `mcts-v2`) as
  `poe2_mcts`'s built-in net after three consecutive `accept_alt` gate wins on shuffled
  `holdout-v3` at 7 points and 100 ms a move: `mcts5/g000` over `mcts4/g000` (56.2%, 226 games,
  +101 nElo), `mcts5/g001` over `mcts5/g000` (51.4%, 696 games, +36 nElo), and `mcts5/g002` over
  `mcts5/g001` (51.0%, 1,014 games, +28 nElo). Head to head on `development-v3` (400 games,
  100 ms), `mcts5/g002` scored 58.4% (+130 nElo, `53-2` in pairs) against `mcts4/g000`.

### Training

- An MCTS recipe can play self-play games from mixed starts: `[selfplay] start_plies = n` passes
  `poe2_mcts_data --start-plies n`, so each game first plays 0 to n unrecorded moves by minimax's
  position-source mix ([docs/mcts-data.md](docs/mcts-data.md#games)).
- An MCTS generation can train on its ancestors' games too: `[training] window = n` adds the train
  splits of up to n - 1 ancestors along its parent chain that the recipe trained, as minimax's
  `window` does. Its validation, candidate checks, and metrics stay on its own games
  ([docs/mcts-training.md](docs/mcts-training.md#window)).
- Both are 0 and 1 by default and enter fingerprints only when they change what a stage does, so
  `mcts1` to `mcts4` keep their fingerprints, commands, and records.
- MCTS training builds its records' inputs once, as 16- and 32-bit numbers, and sums the loss and
  its gradient in float64 over chunks of 8,192 records, so a fit peaks at 0.3 to 0.6 times the
  memory and an evaluation takes 0.3 to 0.6 times as long: on three copies of `mcts4/g000`'s
  corpus an `mcts-v2` fit peaked at 4.4 GiB, where it took 14.0 GiB. The loss and gradient are
  0.21.0's but for the order of float64 sums, which takes L-BFGS along another path since fits
  stop at 500 iterations unconverged: trained again with their recipes' settings, `mcts1/g000`,
  `mcts3/g000`, and `mcts4/g000` keep their selected L2 and their losses to 2.5e-4 but differ in
  55 to 66% of their integers, where the old trainer's own `mcts4/g000` net differs in 47% when it
  reads the same records in reverse order. Recipes keep their fingerprints and records
  ([docs/mcts-training.md](docs/mcts-training.md#memory)).
- `mcts_training` and `mcts_workflow` support `design = "mcts-v3"`: chunked L-BFGS for the policy
  head and GPU/CPU mini-batch AdamW (`--value-epochs`, `--value-batch-size`, `--value-lr`,
  `--value-weight-decay`, `--value-seed`, `--device`) with exact fixed-point folding and
  quantization for the NNUE value head ([docs/mcts-training.md](docs/mcts-training.md)). Existing
  recipes keep their fingerprints and records.

### Browser package

- An MCTS engine with a net searches with the same 0.2 first-play reduction and `mcts-v3`
  WebAssembly `simd128` evaluator, returning what the native engine returns (`engine.info.designs`
  for `search: "mcts"` now includes `mcts-v3`).
- `mctsNets` now ships the five-net chain `mcts5/g002`, `mcts5/g001`, `mcts5/g000`, `mcts4/g000`,
  and `mcts2/g000` (`wasm/mcts-nets.csv`), each verified against native `poe2_mcts` at 20,000
  visits (`wasm/tests/mcts_net_searches.txt`).

## 0.21.0 - 2026-12-16 · net run2/g000 · mcts net mcts4/g000

PUCT (`poe2_mcts` and the browser package's `search: "mcts"` with `evaluator: "policy-value"`) now searches a graph of exact positions rather than a tree, merging transpositions so evaluations and visits found on one move order count on every other line to the same position. In its `mcts-gate` against 0.20.0 on shuffled `holdout-v3` at 7 points and 100 ms a move, it scored 58.2% (88-56-50, 194 games, 95% interval 53.6% to 63.9%, normalized Elo +127, `accept_alt`), and 57.5% on four threads each on `development-v3` (200 games, 53.1% to 62.5%). That gate is this release's one gated change, so it was compared with 0.20.0 by that gate alone. Minimax and MCTS with random playouts are unchanged, return 0.20.0's results, and search as fast in Chromium 151, Firefox 153, and WebKit 26.5 (minimax 0.991 to 1.010, random playouts 1.000 to 1.003); PUCT with `mcts4/g000` runs 0.67 to 0.72 of 0.20.0's speed on one thread in Chromium and Firefox (0.52 in WebKit) and 0.56 to 0.63 on four threads across all three browsers ([research log](docs/research-log.md), 2026-12-16).

### MCTS engine

- PUCT keeps one node for each position reached from the root, however many orders of moves reach
  it, with synced edge shares and fixed-point integer win sums ([docs/mcts.md](docs/mcts.md#puct)).
  It runs 0.67 to 0.74 of 0.20.0's simulations a second on one thread natively and matches 0.20.0's
  thread scaling through eight threads (0.58 to 0.68 of 0.20.0 natively) ([research
  log](docs/research-log.md), 2026-12-16). Because a continued analysis keeps visits gathered
  through other lines to its positions, it no longer matches a fresh search at the same `maxNodes`
  or `go nodes`. Turned and mirrored positions are not merged, and UCB1 with random playouts and
  minimax are unchanged.

## 0.20.0 - 2026-12-15 · net run2/g000 · mcts net mcts4/g000

An engine created with `search: "mcts"` may report a line for every move it visited, `multiPv` up to 49 on the 7x7 board, so a site can choose which to show. No search changed: minimax and MCTS return 0.19.0's results with the same nets. The runner no longer dies when an engine it asks who it is exits quickly, and the checks take a fraction of their time: `make check` about a minute where it took about 6.5, and a clang-tidy warning now fails it. There is no gated change, so the release was compared with 0.19.0 by the same results alone. In Chromium, the one browser timed for this release, the package searches as fast as 0.19.0's: minimax 0.992 to 1.006 and MCTS 0.998 to 1.004 of its speed ([research log](docs/research-log.md), 2026-12-15).

### Browser package

- `multiPv` accepts 1–49 from an engine created with `search: "mcts"`, where it accepted 1–5 on the
  7x7 board as minimax does, so a site can show every move MCTS visited and filter them by
  `visits / nodes` itself. MCTS searches the same whatever it reports, so a request's first lines
  are those of a request for fewer; minimax keeps 1–5, since each line costs it depth.
- The package README says the built-in MCTS net learned from games whose handicaps were drawn from
  4 to 10 points; 0.19.0's still gave the 5.5 points of `mcts2/g000`.

### Runner and engines

- The runner no longer dies when an engine it asks who it is (at the start of an evaluation, a
  gate, or an opening book) exits on the first `quit` before the runner sends its second: on a busy
  machine the engine could win that race, and the runner ended by SIGPIPE without a message, about
  once in 70 runs of the tests in parallel.

### Solved boards

- `poe2_solved_table check` takes `--below-ply <n>`, which compares only the positions with fewer
  than n stones with their best moves.

### Checks

- `make check` runs the tests in parallel, as many as the machine has cores (`TEST_JOBS`), and
  clang-tidy one file a core: on the development machine it takes 61 s in the debug build, where
  it took about 6.5 minutes. The debug build plays smaller versions of its four slowest tests (10
  `exact_stress_short` games instead of 40, opening books searched with 200 nodes instead of
  2,000, and the 5x5 table compared below 6 stones), and the release build plays them in full.
  `make exact-stress` plays its two thread counts at once.
- A clang-tidy warning fails `make check` and CI, where it was only printed; `make fix` still
  applies the fixes it can.
- CI runs on branch pushes that change what it checks, never on tags, cancels a run that a newer
  push replaces, keeps a compiler cache, and builds the browser package only when what goes into
  it changes.

## 0.19.0 - 2026-12-15 · net run2/g000 · mcts net mcts4/g000

MCTS has a new built-in net, `mcts4/g000` (`245f1b2e9421`), the first of a new design, `mcts-v2`, whose policy also reads the pattern of stones on each line through a square. It learned from the same games as `mcts3/g000`, and at 100 ms a move on `holdout-v3` at 7 points it beat 0.18.0's net, `mcts2/g000`, with 58.3% in its gate (264 games, 95% interval 51.7% to 64.6%), and scored 59.8% against minimax with its built-in net (200 games, 51.3% to 67.4%), the first MCTS whose interval against minimax lies above even ([research log](docs/research-log.md), 2026-12-15). Minimax and its net, `run2/g000`, are unchanged: minimax returns 0.18.0's results and searches as fast natively and in Chromium 151, Firefox 153 and 162, WebKit 26.5, and Node 24. Nets of the earlier MCTS designs return what they returned, at 0.18.0's speed natively and in Firefox, WebKit, and Node, and 0.4% slower in Chromium. The new net's search runs 0.80 of `mcts2/g000`'s simulations a second after `d4 c3` and 0.95 to 0.99 after 10 stones, about 0.58M to 0.73M on one thread in the browsers ([research log](docs/research-log.md), 2026-12-15). The net's gate is this release's one gated change, so it was compared with 0.18.0 by that gate alone.

### MCTS

- MCTS's built-in net is `mcts4/g000` (`245f1b2e9421`, design `mcts-v2`), where it was `mcts2/g000`
  (`d88c80ac0089`, `mcts-v1`): `poe2_mcts` and the browser package's `search: "mcts"` search with it
  by default, and the package ships it as `nets/mcts4-g000.poe2net`, first in `mctsNets`, beside
  `mcts2/g000`. It learned from games whose handicaps were drawn from 4 to 10 points, so its chances
  follow the handicap from the first move, where `mcts2/g000`'s, learned at 5.5 points, hardly moved
  in the opening: from the empty board, 2,000 simulations give Player 1 64.4% against 7 points and
  81.2% against 5.5 ([docs/mcts.md](docs/mcts.md#search)). Its search goes deeper: after `d4 a1 c4`,
  20,000 simulations reach depth 5.60 where `mcts2/g000`'s reached 3.24.
- MCTS reports its depth, the average depth of its simulations in the tree, with two decimals,
  rounded down, where it reported the whole part: `poe2_mcts`'s `info depth 3.24` and the browser
  package's `completedDepth` of 3.24 (both computed from whole counts, so the same on every
  device), from which a site can show progress toward the next depth. Minimax's depth stays a whole
  number, and `go depth` and `maxDepth` still stop the search once the average reaches the whole
  depth asked for ([docs/mcts.md](docs/mcts.md#output), [docs/wasm.md](docs/wasm.md)).
- A new MCTS net design, `mcts-v2`: `mcts-v1`'s value, and a policy that also reads the pattern of
  stones on each line through a square, one weight per pattern and marked square in each phase
  (30,436 weights where `mcts-v1` has 5,425). `poe2_mcts`, the browser package (`engine.info.designs`),
  and training read it, and nets of the earlier designs search as before
  ([docs/mcts.md](docs/mcts.md#mcts-v2)).

### Training

- A recipe whose gate or comparison names an opening book balanced for another handicap is
  refused when it loads (`plan`, `validate`), where the runner refused it only when the match
  started, and an MCTS recipe's `plan` names its gate's handicap when it is not 5.5 points, as a
  minimax recipe's does ([docs/training-workflow.md](docs/training-workflow.md#handicap)).
- An MCTS recipe can start from a net another run trained: `[models]` names MCTS nets archived
  under `models/`, and a generation whose `parent` is one of them is taught by that net and gated
  against it, so a new run's first generation can play the built-in net in its gate and replace
  it by `handoff` ([docs/mcts-training.md](docs/mcts-training.md#recipes)).

## 0.18.0 - 2026-12-15 · net run2/g000 · mcts net mcts2/g000

The game's handicap is 7 points, where it was 5.5, and equal scores after it are a draw, and everything defaults to it: the engines, the runner, the browser package, and the gates, which play on new balanced opening books for 7 points. The built-in nets are unchanged, `run2/g000` (`167376a49b9f`) and `mcts2/g000` (`d88c80ac0089`), and so is how the engines search: minimax chooses the same moves at every handicap and returns 0.17.1's moves and node counts with scores 3 half-points lower, and a request that names 5.5 points (`handicapHalfPoints: 11`) returns what 0.17.1 returned. Minimax searches as fast as 0.17.1 natively and in Chromium 151, Firefox 153 and 162, WebKit 26.5, and Node 24, and so does MCTS at 5.5 points; at 7 points it searches different trees, at 0.93 to 1.09 times 0.17.1's simulations a second depending on the position ([research log](docs/research-log.md), 2026-12-15). The runner tells the engines the handicap in every game and engines through 0.17.1 cannot play in it, so this release was compared with no earlier one: it is the base of later gates and comparisons.

### Rules

- Player 2's handicap is 7 points, where it was 5.5, and a game whose scores are equal after it is
  a draw. 7 points is the best estimate of the empty board's value with best play: minimax playing
  itself from the best first moves at 1 to 100 million positions a move ends 7 points ahead for
  Player 1, and MCTS wins as Player 1 against 6.5 points and loses against 7.5. So with best play,
  as far as is known, the game is a draw ([docs/rules.md](docs/rules.md),
  [research log](docs/research-log.md), 2026-12-14).

### Runner and engines

- Games can be played to any handicap: `poe2_runner match`, `series`, and `eval` take
  `--handicap-half-points <n>` (0 through 1000, the game's 14 by default) and judge each game by
  it. A game with equal half-points has no winner and scores half a point. The runner tells the
  engines the handicap in every `position` command (`position startpos handicap <n> moves ...`),
  and a command without one means 7 points, so the released engines, through 0.17.1, which
  understand no handicap, cannot play in this runner, and this release's engines in theirs would
  play to 7 points while it judges to 5.5 ([docs/runner.md](docs/runner.md#engine-stdio-protocol)).
- `poe2_minimax` plays the same moves at every handicap and reports its scores against it, so
  against 7 points its scores are 3 half-points lower than 0.17.1's. `poe2_mcts` searches to the
  handicap it is given. Its built-in net learned from games to 5.5 points, so its chances of
  winning at 7 points are rough early in a game.
- The results ledger records each run's handicap in a new last column, `handicap_half_points`, and
  `eval` writes it at any handicap; the rows from before get 11, 5.5 points, which they were all
  played to. An eval run to a handicap other than 5.5 points names it in its manifest and run ID
  ([docs/evaluation.md](docs/evaluation.md#saved-runs)).

### Opening books

- New balanced books for 7 points, `development-v3.txt` and `holdout-v3.txt`, are the books of
  `make eval-gate` and `make eval-smoke`, which now play to 7 points (`HANDICAP_HALF_POINTS=14`).
  Half of each length's 660 openings from 6 plies on come from plausible lines, each move drawn from
  the best few of a short search, and half from random lines as before; at 4 plies, where there are
  only about 113 plausible positions, random lines fill the rest. Their correction,
  `balance-correction-v3.txt`, was fitted on 12,630 games of 0.17.1's minimax against itself to 7
  points, and is close to no correction at all: the current search hardly over-rates the first
  player, where v0.3.2's did by 3 points. On held-out openings its bias was +0.06 points, and the
  first player scored 53.5% on the openings it keeps
  ([docs/evaluation.md](docs/evaluation.md#balanced-books), [research log](docs/research-log.md),
  2026-12-14). A score on them cannot be compared with one on the v2 books.
- A balanced book names the handicap it was balanced for in its header, one without the line was
  balanced for 5.5 points, and `eval` and `series` refuse to play it to another, so the v2 books
  play only to 5.5 points (`HANDICAP_HALF_POINTS=11`).
- The opening tools work at any handicap: `fit-balance` reads it from the runs' manifests and
  records it in the correction, and `generate-balanced` balances for the correction's.
  `generate-balanced` takes `--sources random,plausible` and the plausible lines' settings, keeps a
  quota for each length and source, and takes several previous books a side.
  `generate-candidates` writes the unfiltered openings to play for a correction.

### Training

- MCTS self-play can draw each game's handicap from a range: `poe2_mcts_data` takes
  `--handicap-min-half-points` and `--handicap-max-half-points` (0 through 100, both 11 by
  default), plays and judges each game to its handicap, and records it in a byte that was reserved,
  so a corpus played to 5.5 points is the same as before byte for byte. Positions merge only with
  copies played to the same handicap. `poe2_mcts_infer` reads an optional handicap after a
  position's bitboards ([docs/mcts-data.md](docs/mcts-data.md#handicaps)).
- A recipe's gates and comparisons take `handicap_half_points`, minimax's and MCTS's alike. One that
  names none plays to 5.5 points, as every recipe did before, so the recorded runs keep their
  fingerprints and records; another handicap enters both, the run's manifest must name it, and
  promotion requires the ledger row to record it
  ([docs/training-workflow.md](docs/training-workflow.md#handicap)).
- `models/index.csv`, `models/mcts-index.csv`, and `models/comparisons.csv` name each gate's and
  comparison's handicap in a new last column, `handicap_half_points`; every row recorded so far
  says 11, 5.5 points ([docs/training-workflow.md](docs/training-workflow.md#gate-promotion)).
- An MCTS recipe's `[selfplay]` takes `handicap_min_half_points` and `handicap_max_half_points`
  (both 11 by default, which keeps the recorded runs' fingerprints), and the trainer reads each
  record's margin against its own handicap; no net has learned from such games yet
  ([docs/mcts-training.md](docs/mcts-training.md)).

### Browser package

- On 7x7 the default `handicapHalfPoints` is 14, 7 points, where it was 11, and
  `defaultHandicapHalfPoints[7]` says so. A request without a handicap evaluates 3 half-points
  lower than in 0.17.1, with the same moves and node counts, and with MCTS the games that end level
  count as draws (`drawRate`). A request that names 11 returns what 0.17.1 returned
  ([docs/wasm.md](docs/wasm.md#evaluations-and-handicaps)).

## 0.17.1 - 2026-12-14 · net run2/g000 · mcts net mcts2/g000

The built-in nets are unchanged: `run2/g000` (`167376a49b9f`) and `mcts2/g000` (`d88c80ac0089`), and so are both searches' results: minimax returns what 0.17.0 returned, and so does MCTS on one thread at the same number of simulations, natively and in the browser package. MCTS searches faster: on one thread with its net 2.0 times 0.17.0's simulations a second natively and 1.7 to 2.2 times in the browsers; on four threads natively 1.4 times, and in the browsers about 1.4 times in Chromium and Firefox and about 3 times in WebKit, where 0.17.0's threads were slowed by WebKit's atomic loads. At 100 ms a move on the balanced holdout book, natively, this release's MCTS scored 57.0% against 0.17.0's on one thread over 2,000 games (95% interval 55.1% to 59.2%, an estimated +88 normalized Elo), and 53.8% on four threads against 0.17.0's four threads over 400 games (49.2% to 58.6%). Minimax's code did not change, and it searches as fast as with 0.17.0 in Chromium 151 and Firefox 153 and 162; in WebKit 26.5 and Node 24 it searches 0.99 to 1.00 of 0.17.0's positions a second, running the same instructions in 0.3 to 0.6% more cycles in Node, for a reason not found ([research log](docs/research-log.md)).

### MCTS engine

- MCTS searches faster, with the same results at a fixed number of simulations: natively on one thread, PUCT with the built-in net runs 2.0 times 0.17.0's simulations a second (1.02 million after `d4 c3`), UCB1 with random playouts 1.4 to 1.5 times (1.55 million), and two, four, and eight threads with the net 1.6, 1.4, and 1.2 times. It goes down the tree on the board's bits, judges a leaf by the net from them, orders a node's children by prior only when the node is reached again, on threads too, and compares children with vector instructions; threads no longer pass between them the cache line that holds the tree's address with every place they take in it; and on Linux the tree lies in huge pages where the kernel allows them, which gave searches of 3 s 2.5 to 5.5% more simulations ([docs/mcts.md](docs/mcts.md#memory)).

### Browser package

- MCTS runs 1.7 to 2.2 times 0.17.0's simulations a second with its net and 1.4 to 1.7 times with random playouts, and returns what 0.17.0 returned at the same `maxNodes`: one thread with the net runs 0.68 to 0.75 million in Chromium 151, Firefox 153, WebKit 26.5, and Node 24, where 0.17.0 ran 0.32 to 0.44 million. Most of the browsers' gain came from keeping the search's loop out of one very large function, which they optimized only late in a search ([docs/wasm.md](docs/wasm.md#mcts)).
- MCTS's threads read the tree's counts with plain loads instead of WebAssembly's atomic loads, which WebKit compiled as writes before its change of 2026-10-20 (bug 327931), so that each thread took the tree's lines from the others: in WebKit 26.5 0.17.0's four threads ran 1.5 times its one thread (0.49 million simulations a second), and four threads with this release's faster simulations would have run half of one. Four threads now run 1.41 to 1.69 million in Chromium 151, Firefox 153, and WebKit 26.5, about twice one thread, and in Chromium and Firefox 2 to 6% more than with atomic loads. One thread searches as before, with the same results and speed ([docs/mcts.md](docs/mcts.md#threads)).

## 0.17.0 - 2026-12-13 · net run2/g000 · mcts net mcts2/g000

The built-in minimax net is unchanged: `run2/g000` (`167376a49b9f`), and so is minimax: a request without `search: "mcts"` returns what 0.16.0 returned, as fast in Chromium 151, Firefox 153 and 162, WebKit 26.5, and Node 24 ([research log](docs/research-log.md)). MCTS now has a built-in net of its own, `mcts2/g000` (`d88c80ac0089`), the first net of MCTS's training pipeline, and searches by PUCT with it by default, natively and in the browser package, on threads too. At 100 ms a move on the balanced holdout book, natively on one thread, this release's MCTS scored 71.0% against 0.16.0's over 2,000 games (95% interval 68.2% to 73.9%, an estimated +192 normalized Elo), and 56.0% against minimax with its built-in net over 200 games (48.6% to 63.9%), where random playouts have scored under 30%. In the browser package one thread runs 0.33 to 0.39 million of its simulations a second, about 0.4 of what random playouts run; those remain an option and return what 0.16.0's MCTS returned, as fast.

### MCTS engine

- `poe2_mcts` has a built-in net, `mcts2/g000` (`d88c80ac0089`), compiled into it as minimax's net is into minimax, and searches by PUCT with it by default. `--version` and the handshake name it. `--selection ucb1 --value playout` searches as 0.16.0 did by default, and `--value playout` alone is refused rather than searched by UCB1 in PUCT's place. `--value net` without `--net` now reads the built-in MCTS net, where through 0.16.0 it read minimax's; give minimax's net file for that. The self-play tool `poe2_mcts_data` keeps UCB1 with random playouts as its default ([docs/mcts.md](docs/mcts.md#options)).
- PUCT searches on threads (`--threads`), sharing one tree without locks as UCB1 does: the first thread to reach a position adds its children, and the others judge it by the net meanwhile. One thread searches as before. Four threads run 2.7 times the simulations of one, and eight 3.8 times ([docs/mcts.md](docs/mcts.md#threads)).

### Browser package

- `createEngine({ search: "mcts" })` searches by PUCT with MCTS's own built-in net, `mcts2/g000` (`d88c80ac0089`, design `mcts-v1`), as `poe2_mcts` now does by default. Through 0.16.0 it searched by UCB1 with random playouts, which `evaluator: "random-playouts"` still gives, with the same results as 0.16.0. MCTS's evaluators are `"policy-value"` (the default) and `"random-playouts"`, listed in the new `supportedMctsEvaluators`, and `engine.info.evaluator` reports the one in use where it was `null`. With the net, `evaluationHalfPoints` of a result and of its lines is `null`: the net gives chances of winning, not margins, so `winRate` is the evaluation; `visits`, `winRate`, and `drawRate` are as before. With random playouts it is still the simulations' mean margin. The net learned from games at the standard 5.5 points, so at another `handicapHalfPoints` its win rates are rough until late in a game, where the simulations finish games. It searches on `threads` as before ([docs/wasm.md](docs/wasm.md#mcts)).
- The package ships MCTS's nets as it ships minimax's: `nets/mcts2-g000.poe2net`, listed in the new manifest `mctsNets`, whose entries have the shape of `nets`' entries. `net` given with `search: "mcts"` loads an MCTS net, where through 0.16.0 it was a `TypeError`, and an engine reports it in `engine.info.net` and MCTS's designs in `engine.info.designs`. A minimax net with MCTS, or an MCTS net with minimax, is a `NetLoadError` ([docs/wasm.md](docs/wasm.md#nets)).

### Training

- `poe2-train handoff --apply` installs an MCTS run's gate winner as `poe2_mcts`'s built-in net, `engines/mcts/nets/default.poe2net`, and raises the patch version, as it does for minimax. It refuses a net whose gate did not decide `accept_alt` or is not recorded, and once a built-in net is installed, one whose gate did not play it. An MCTS training gate against `playouts` passes it `--selection ucb1 --value playout`; the recorded gates of `mcts1/g000` and `mcts2/g000` passed no arguments and keep that ([docs/mcts-training.md](docs/mcts-training.md#promotion)). It also adds the net to the browser package: its row at the top of `wasm/mcts-nets.csv` and its search in `wasm/tests/mcts_net_searches.txt`, from `poe2_mcts` built at the current commit, as for minimax's nets.

## 0.16.0 - 2026-12-13 · net run2/g000

The built-in net is unchanged: `run2/g000` (`167376a49b9f`), and so are both searches: a request without `evaluator` returns what 0.15.0 returned, as fast in Chromium 151, Firefox 153 and 162, and WebKit 26.5, and in Node 24 about 0.5% slower in searches of a second, for where V8 places the same code ([research log](docs/research-log.md)). Minimax in the browser package can now judge positions without a net, with the evaluator of the engine before nets (v0.1), and `poe2-train handoff --apply` adds the net it installs to the package's list.

### Browser package

- `createEngine({ evaluator: "two-ply-closure" })` analyzes the 7x7 board with minimax judging positions without a net: by the exact result of the next two placements, scored by the board alone, as the v0.1 engine did and as the native engine's `--evaluator two-ply-closure` does, with which its analyses agree. `evaluator` is `"pattern-gain"` by default, with the net, as through 0.15.0; `supportedEvaluators` lists both, and `engine.info.evaluator` reports the one given, or `null` with MCTS. `net` given with `"two-ply-closure"`, and any `evaluator` with `search: "mcts"`, is a `TypeError`. `run1/g000`, the first net, scored 91.7% against the v0.1 engine, and each later net beat the one before it ([docs/wasm.md](docs/wasm.md#without-a-net)).

### Training

- `poe2-train handoff --apply` also adds the net it installs to the browser package: its row at the top of `wasm/nets.csv`, from its row in `models/index.csv`, and its search in `wasm/tests/net_searches.txt`, from `poe2_minimax` built at the current commit in `build/by-commit/`. It refuses, before changing anything, a net that did not win its gate against the net at the top of the list, which keeps the list strongest first. Through 0.15.0 both lines were added by hand ([docs/training-workflow.md](docs/training-workflow.md#candidate-handoff)).

## 0.15.0 - 2026-12-13 · net run2/g000

The built-in net is unchanged: `run2/g000` (`167376a49b9f`), and so are both searches and the engine file's code. The browser package now ships the minimax nets a site may offer, `run2/g000` (the built-in net), `run1/g002`, `run1/g001`, and `run1/g000`, and a manifest, `nets`, that lists them strongest first with the gate each won.

### Browser package

- The package ships the minimax nets a site may offer, as `nets/<run>-<generation>.poe2net`, which `package.json` exports, and `index.mjs` exports `nets`, their manifest, strongest first: `run2/g000` (the built-in net, `pattern-gain-v2`), `run1/g002`, `run1/g001`, and `run1/g000` (`pattern-gain-v1`). Each entry gives the net's `name`, `id`, and `sha256` as `engine.info.net` reports them once it is loaded, its `design`, its `file`, whether it is `builtIn`, and the `gate` it won to be kept (score, games, opponent, and opening book), and each net searches exactly as with `--net` natively. Through 0.14.0 a site had to obtain net files itself. `createEngine({ net })`, `NetLoadError`, and `engine.info.net` are unchanged ([docs/wasm.md](docs/wasm.md#nets)).

## 0.14.0 - 2026-12-13 · net run2/g000

The built-in net is unchanged: `run2/g000` (`167376a49b9f`), and so are both searches: a request without `stopId` returns what 0.13.1 returned, as fast in Chromium 151, Firefox 153, WebKit 26.5, and Node 24. A 7x7 analysis can now be stopped without ending its Worker, and returns within a millisecond. The engine file is 35.6 KB larger (1,210 KB) and 1.4 KB smaller gzipped. Natively, at 100 ms a move on the balanced holdout book, MCTS with the change scored 51.3% against 0.13.1's in its gate (2,000 games, 95% interval 48.6% to 54.1%).

### Browser package

- A 7x7 analysis can be stopped without ending its Worker. `engine.stopSignal` is one 32-bit integer in the engine's shared memory, and a request with `stopId` searches while that integer holds it; once another thread changes it, the search stops as when its time runs out, returns what it has, and the engine keeps its table or tree. The page stores a new value before each request it sends and another to stop, which needs a cross-origin isolated page to receive `stopSignal` from the Worker; on any page the Worker can stop its own analysis from `onProgress`. Measured in Node, Chromium 151, Firefox 153, and WebKit 26.5, a search returns 0.1 to 0.7 ms after the store, or once MCTS has finished pruning a full tree. Through 0.13.1 the only way to stop a search was to terminate its Worker, which loses the table or tree. A request without `stopId` searches as before, and `stopId` outside the 32-bit range returns the new error `invalid_stop_id` ([docs/wasm.md](docs/wasm.md#stopping-an-analysis)).

## 0.13.1 - 2026-12-12 · net run2/g000

The built-in net is unchanged: `run2/g000` (`167376a49b9f`), and so are minimax's searches. MCTS's random playouts run 1.4 to 1.7 times as many simulations a second, natively and in every browser, with the same results, which also recovers 0.13.0's MCTS loss in Node. At 100 ms a move on the balanced holdout book, natively on one thread, the faster MCTS scored 55.1% against 0.13.0's in its gate (430 games, 95% interval 50.0% to 60.6%) and 29.0% against minimax with the built-in net (200 games, 20.7% to 36.6%).

### Browser package

- One thread of MCTS runs 1.4 to 1.7 times the simulations a second of 0.12.0 in Chromium 151, Firefox 153, WebKit 26.5, and Node 24, where 0.13.0 ran 2 to 5% fewer than 0.12.0 in Node; four threads run 1.25 to 1.4 times 0.13.0's in Chromium and 1.05 to 1.16 times in WebKit. A search returns what it did. Minimax is unchanged ([research log](docs/research-log.md)).

### MCTS engine

- A random playout draws the same moves as before but records only which player takes each square, and scores the full board once at the end from the two bitboards, where it made every move on a full position: the release build runs 1.4 to 1.5 times the simulations a second, with the same results. The game library's `score_of_pieces` gives a player's score from their bitboard alone.

## 0.13.0 - 2026-12-12 · net run2/g000

The built-in net is unchanged: `run2/g000` (`167376a49b9f`), and so are minimax's searches. MCTS analyzes as minimax does, natively and in the browser package: it reports while it searches, gives every line its variation, depths, and draw rate, keeps improving once its tree is full, continues the tree of the analysis before it, and searches on threads. A request with `maxNodes` needs no `searchTimeMs`. Over 2,000 games at 100 ms a move on the balanced holdout book, natively on one thread, this release's MCTS scored 52.6% against 0.12.0's (95% interval 49.8% to 55.4%, an estimated +24 normalized Elo). In the browser package one thread of MCTS runs 2 to 5% fewer simulations a second than 0.12.0's in Node, and one thread of minimax about 1% fewer positions a second in Firefox (below).

### Browser package

- MCTS analysis reports as minimax's does. `onProgress` is called whenever another move becomes the most visited, at least every 500 ms while the search runs, and last with the result; each report is what the search would have returned had it stopped then, and reporting changes no result, so a search with `maxNodes` still returns the same result on every device. Through 0.12.0 it was called once, at the end. Every line's `principalVariation` now follows its move's most visited replies; only the first line's did. `completedDepth` is the average depth of the simulations in the tree, rounded down, where it was the length of the first line's variation, and the new `selectiveDepth` is the deepest (Lc0's depth and seldepth). Each line adds `drawRate`, the share of its simulations that drew, which a whole-point handicap allows, so that Player 1 wins `winRate - drawRate / 2` and loses `1 - winRate - drawRate / 2`; `winRate` keeps its meaning. Minimax's results are unchanged and have none of the new fields ([docs/wasm.md](docs/wasm.md#mcts)).
- An MCTS engine searches on the `threads` it was created with, sharing one tree; through 0.12.0 it searched on one thread whatever `threads` said. One thread, the default, searches as before ([docs/wasm.md](docs/wasm.md#mcts)).
- An MCTS analysis continues the tree of the analysis before it when its position is that one's or follows it by moves the tree holds, so an analysis board stepping forward through a game starts each analysis with about half the simulations of the one before. `nodes` and `maxNodes` count the root's visits, those reused included, and `reset()` starts a new tree. Through 0.12.0 every analysis started a new tree, so the same position's result did not depend on the analyses before it; now the same analyses from a new engine or after `reset()` return the same results on every device ([docs/wasm.md](docs/wasm.md#mcts)).
- An MCTS analysis keeps improving after its tree is full, which in a browser takes about 2.5 seconds with the default `hashMb`: the search prunes the tree, as the MCTS engine's entry below describes. An engine created with `search: "mcts"` sets aside 1/256 more memory for it ([docs/wasm.md](docs/wasm.md#mcts)).
- `searchTimeMs` may be left out of a request that has `maxNodes`, which then stops the search with `maxDepth` alone; a search's time grows with its positions, not with the depth they reach. A request with neither is refused as before ([docs/wasm.md](docs/wasm.md#use)).
- With MCTS, `maxDepth` stops the search once `completedDepth`, its simulations' average depth, reaches it, as Lc0's `go depth` does; through 0.12.0 it was ignored. `net` given with `search: "mcts"`, which reads no net, makes `createEngine` reject with a `TypeError`; through 0.12.0 the net was loaded and not used ([docs/wasm.md](docs/wasm.md#mcts)).
- One thread of minimax searches as many positions a second as in 0.12.0 in Chromium 151, WebKit 26.5, and Node, and about 1% fewer in Firefox 153 (a Mozilla build), for a reason not found: its code is 0.12.0's byte for byte ([research log](docs/research-log.md)). One thread of MCTS runs as many simulations a second as in 0.12.0 in the three browsers and 2 to 5% fewer in Node, where its random playouts are no longer inlined into the search loop; four threads run 2.0 to 2.6 times as many as one in the browsers. The engine file is 25 KB larger (1,173 KB).

### MCTS engine

- `--threads <n>` (1 to 256, 1 by default) has that many threads search each position, sharing one tree without locks: a simulation counts its visit on the way down, so that simulations in flight look like losses and the threads spread over the tree, and adds its result atomically on the way up. One thread searches as before. PUCT searches on one thread, and `--threads` above 1 with it is refused. The handshake reports `threads` ([docs/mcts.md](docs/mcts.md#threads)).
- A search continues the tree of the search before it when its position is that one's root or follows it by moves the tree holds, at the same handicap: the position's node becomes the root and keeps its subtree. `go nodes` counts the root's visits, those reused included, as Lc0 does. `newgame` forgets the tree, and `--tree-reuse off` starts every search anew, as through 0.12.0. The handshake reports `tree-reuse`, and the diagnostics line `reused`, the root's visits from earlier searches. `poe2_mcts_data` searches every position from a new tree, so its corpora do not change ([docs/mcts.md](docs/mcts.md#tree-reuse)).
- A full tree is pruned so that the search keeps growing it: the subtrees below the least visited nodes are removed, at least half the tree, and those nodes keep their results and are expanded again when the search returns to them. Through 0.12.0 a full tree stopped growing, which left a long search barely better than one that had just filled its tree. A search that never fills its tree returns what it did, and the diagnostics line counts `prunings` ([docs/mcts.md](docs/mcts.md#memory)).
- `go depth <n>` stops a search once its simulations' average depth, the `depth` it reports, reaches n, as Lc0's does; through 0.12.0 it was ignored. A search still needs `nodes` or `movetime`, since a depth the simulations never reach would never stop it ([docs/mcts.md](docs/mcts.md#limits)).
- A search with an MCTS net takes any handicap from -1,000 to 1,000 half-points: the net reads it in the side to move's margin, as it reads the standard one, and finished games are judged against it. Through 0.12.0 such a search refused every handicap but 5.5 points, which cannot end level, so PUCT never met a draw; now a PUCT node counts its draws, in 48 bits of what was padding, and PUCT's `wdl` gives them. At the standard handicap every search returns what it did ([docs/mcts.md](docs/mcts.md#search)).
- While it searches, `poe2_mcts` sends an `info` line of what it would answer then, whenever another move becomes the most visited and at least every 500 ms. Its `info` lines add `seldepth` and `wdl` (the best move's wins, draws, and losses in thousandths, for the side to move), and give `depth` as the average depth of the simulations in the tree. A search returns what it returned before, and every move at the root now has its own principal variation and draw count; a node still takes 48 bytes ([docs/mcts.md](docs/mcts.md#output)).

## 0.12.0 - 2026-12-11 · net run2/g000

The built-in net is unchanged: `run2/g000` (`167376a49b9f`), and so are minimax's searches. The browser package can search the 7x7 board by Monte Carlo tree search instead of minimax (`createEngine({ search: "mcts" })`), and can limit a search by nodes (`maxNodes`), which gives an opponent the same strength on every device. The repository adds the MCTS engine, `poe2_mcts`, with a self-play data tool and a training workflow for nets of its own; the package's MCTS judges positions by random playouts and uses no net. At 100 ms a move it scored 26.6% against minimax with the built-in net (1,000 games, natively).

### Engine

- A `go movetime` of about 292 years or more (above about 9.2 trillion ms; the protocol accepts up to 2^63 − 1) is now a time limit that never runs out. Through 0.11.0 it overflowed minimax's deadline, which then fell anywhere: `go movetime 9223372036854775807` answered the first empty square at once without finishing a depth, and `go movetime 288230376151716744` searched for 5 seconds. Shorter times search as before, and the runner, gates, and the browser package never send such a time. The engines share the one function that makes a deadline (`poe2::engine::deadline_after`).

### Browser package

- `analyze` takes `maxNodes`, a limit on the positions a 7x7 search may search, as the native engine's `go nodes`. Such a search runs on one thread, so a new engine returns the same move for it every time and on any device: an opponent of fixed strength. `searchTimeMs` stays required and the first limit reached stops the search; the 3x3 and 5x5 boards ignore it. A request without it returns what it did ([docs/wasm.md](docs/wasm.md#use)).
- `createEngine({ search: "mcts" })` searches the 7x7 board with the MCTS engine (below) in its default settings, random playouts and UCB1, instead of minimax; `search` is `"minimax"` by default, `supportedSearches` lists both, and `engine.info.search` reports it. A request is the same for both. With MCTS, `nodes` and `maxNodes` count simulations, each line adds `visits` and `winRate` (Player 1's share of its simulations' results), `evaluationHalfPoints` is Player 1's mean final margin of those random games, only the first line has a principal variation beyond its move, `exact` is always false, the search runs on one thread, and `hashMb` is the memory of its tree. With `maxNodes` it returns the native engine's result, the same on every device and on a reused engine. An engine created without `search` returns what 0.11.0 returned ([docs/wasm.md](docs/wasm.md#mcts)).
- On the development machine an MCTS engine runs 0.52 to 0.60 million simulations a second in Chromium 151, Firefox 153, and WebKit 26.5, 0.76 to 0.84 of the native engine's. Natively, at 100 ms a move on the balanced holdout book, it scored 26.6% against minimax with the built-in net (266 to 734, 95% interval 22.6% to 30.3%, nothing in the ledger) ([research log](docs/research-log.md)).
- One thread of minimax searches as many positions a second as in 0.11.0: 0.996 to 1.008 times in Chromium 151, Firefox 153, and WebKit 26.5, and 1.00 to 1.02 in Node 24. The engine file is 56 KB larger (1,148 KB) for MCTS's code, and `apiVersion` is still 1.

### MCTS engine

- `engines/mcts` is a second engine for the 7x7 game, `poe2_mcts`: a Monte Carlo tree search (UCT), an experiment to improve in measured steps. It judges the position a simulation reaches by a game of uniformly random moves (`--value playout`, the default) or by minimax's `pattern-gain` net (`--value net`, with `--net <file>` as minimax takes it), whose score a fitted curve turns into a chance of winning (`tools/mcts_win_chance.py`). Selection maximizes the chance of winning (`--objective win`, the default) or the mean point margin (`--objective margin`), and every node keeps both; its exploration constant is 0.5 (`--exploration`), which beat UCT's √2 in a gate. It plays through the engine protocol, so the runner can match it against minimax (`mcts/poe2_mcts` in eval). A search with a simulation limit gives the same result for a position every time, in the debug and release builds alike: the engine is compiled without fused multiply-adds, which the release build's would otherwise use. The release build runs about 0.7 million simulations a second on one thread with either value. Minimax is unchanged ([docs/mcts.md](docs/mcts.md)).
- With a net of its own, `poe2_mcts --selection puct --value net --net <file>` searches by PUCT, as AlphaZero does: the net gives a position the side to move's chance of winning and a prior for each move, and a position's moves are all added at once with their priors. The first design, `mcts-v0`, is deliberately tiny (182 numbers, read from each square's gains and the margin), for building the training pipeline. MCTS nets use minimax's net file format, and minimax refuses them. `poe2_mcts_infer` prints a net's integer outputs for positions. UCB1 stays the default and searches as before; the handshake and `--version` also name the selection now (`selection ucb1`) ([docs/mcts.md](docs/mcts.md#puct)).
- Design `mcts-v1` adds to `mcts-v0`'s value the patterns of stones on the board's 36 scoring lines and 19 summaries of the gains, as minimax's `pattern-gain` reads them, each weighted by the ply (5,425 weights); its policy is `mcts-v0`'s. UCB1 can also judge positions by an MCTS net's value (`--value net` with such a net and `--objective win`) ([docs/mcts.md](docs/mcts.md#mcts-v1)).
- Run `mcts2` trained `mcts2/g000` (design `mcts-v1`) on random playouts' games, and it beat MCTS with random playouts 81 to 27 in its gate (PUCT, 100 ms a move). `mcts2/g001`, trained on `g000`'s games, lost to it 114 to 150, and the first run's `mcts1/g000` (design `mcts-v0`) lost its gate 0 to 70. All three are archived in `models/` and listed in `models/mcts-index.csv`. No MCTS net is built in, and the browser package uses none ([docs/mcts-training.md](docs/mcts-training.md), [research log](docs/research-log.md)).
- A change to MCTS is gated against the MCTS before it with minimax's gate settings and recorded in `eval/results.csv` with kind `mcts-gate`: `make eval-gate KIND=mcts-gate`, where `KIND` sets the kind `eval-gate` records ([docs/evaluation.md](docs/evaluation.md#mcts-gates)).
- `poe2_mcts_data` makes training data for MCTS's nets from games the engine plays against itself, with either selection: each move's root visits and the game's result, merged by position under the board's turns and mirrors, split into train, validation, and test by position, and the `mcts-v0` inputs of each. A corpus is the same byte for byte for any number of threads and any chunking ([docs/mcts-data.md](docs/mcts-data.md)).
- `poe2_mcts_data --start-plies <n>` starts each game from a position reached by a number of unrecorded moves, drawn from 0 through n and made by a player drawn from minimax's position-source mix (random, largest gain, gain less the reply, and the search with some random moves), so that a corpus holds positions the search's own play does not reach. Without it games start from the empty board and corpora are unchanged byte for byte ([docs/mcts-data.md](docs/mcts-data.md#games)).
- `poe2-train` trains MCTS's nets: a recipe whose `[run]` names `engine = "mcts"` plays self-play games with each generation's parent, trains a net of the recipe's design (`mcts-v0` by default, or `mcts-v1`) on them, checks it against the engine (the same outputs, turned and mirrored too, inputs that agree with the rules, and searches that repeat), and gates it against the parent with kind `mcts-training-gate`. The first generation's parent is MCTS with random playouts. `promote-gate` records a gate in `eval/results.csv`, archives the net and its record in `models/`, and adds a row to `models/mcts-index.csv`. Minimax's recipes plan, validate, and run as before. `poe2_training.mcts_training` fits a net, and `poe2_training.mcts_candidate` exports and checks one ([docs/mcts-training.md](docs/mcts-training.md)).

## 0.11.0 - 2026-12-08 · net run2/g000

The built-in net is unchanged: `run2/g000` (`167376a49b9f`), and so are 7x7 searches. The browser package analyzes the 3x3 board, exactly and at once, from a table of the whole game in the engine file. On the 3x3 and 5x5 boards the default handicap is now the board's value, so that perfect play draws.

### Browser package

- The 3x3 board is analyzed exactly: `boardSizes: [3]` and `boardSize: 3`, in `a1`–`c3` notation, with `multiPv` from 1 through 9. The table of the whole 3x3 game (504 bytes, `engines/solved/tables/3x3.poe2table`) is in the engine file, so the board downloads nothing more, and every answer comes from the table: `nodes` is 0 and every line reaches the end of the game. `supportedBoardSizes` is `[3, 5, 7]`. The engine file is 34 KB larger (1,093 KB) ([docs/wasm.md](docs/wasm.md#board-sizes)).
- On a solved board a request without `handicapHalfPoints` gives Player 2 the board's value, so that perfect play draws: 14 half-points on 3x3 and 16 on 5x5, where 5x5's default was 11. A 5x5 request that names no handicap now evaluates 5 half-points lower; one that names 11 returns what it did. The 7x7 default stays 11, and a 7x7 request returns what 0.10.0 returned. The defaults are exported as `defaultHandicapHalfPoints`, `{ 3: 14, 5: 16, 7: 11 }` ([docs/wasm.md](docs/wasm.md#evaluations-and-handicaps)).
- The type declarations (`index.d.ts`) give 0.10.0's limits, which their comments did not: `hashMb` and `info.hashMb` up to 2048, and `threadSupport()` up to 256 threads. The types themselves are unchanged.

## 0.10.0 - 2026-12-08 · net run2/g000

The built-in net is unchanged: `run2/g000` (`167376a49b9f`), and so are searches. Up to 256 threads can now search one position together, natively, in gates, and in the browser package, where 64 could natively and 16 in the browser. The browser package's table can be up to 2048 MiB, where it could be 1024.

### Engine

- `--threads <n>` goes up to 256 instead of 64, and so does `SearchOptions::threads`. On 256 threads the exactness check found nothing wrong: 1,500 games, and every one of 16,783 results the search called exact matched a full play-out. ThreadSanitizer found no race either. Nothing above 16 threads was timed, since the development machine has 16 logical processors ([docs/api.md](docs/api.md#minimax-command-line)).

### Browser package

- `createEngine({ threads })` goes up to 256 threads: `threadSupport()` gives the logical processors the browser reports, up to 256 instead of 16. Each thread after the first still adds 2 MiB to the engine's memory, of which about 1.1 MiB is used (measured in Node on up to 256 threads).
- Each thread after the first is a Worker. Firefox lets a site have 512 Workers and holds back the rest, so in Firefox keep a site's engines under 512 threads in all. Firefox up to 153, ESR 153 included, freezes the thread that created a held-back Worker when it starts. From 154, a held-back engine loads once others are disposed. WebKit reports at most 8 logical processors, so an engine there has at most 8 threads. Chromium 151 ran three engines of 256 threads at once ([docs/wasm.md](docs/wasm.md#workers)).
- `hashMb` goes up to 2048 instead of 1024. The engine file allows a memory of up to 4 GiB, the most a 32-bit WebAssembly memory can address, instead of 2 GiB. The largest engine (a 2048 MiB table, both boards, and 256 threads) is given 2,638 MiB and needs 2,378. Natively, a 2048 MiB table reached a depth no sooner than a 1024 MiB one in searches of 30 s on 1 and 8 threads. It may help in searches of minutes on many threads, which were not measured ([docs/research-log.md](docs/research-log.md)).
- An engine with options 0.9.0 accepted searches as it did in 0.9.0. One thread with the default table searches 0.99 to 1.01 times the positions a second of 0.9.0 in Chromium 151, Firefox 153, WebKit 26.5, and Node 24. The engine file still loads in the oldest browsers the package supports (tested in Chromium 93, Firefox 89, and WebKit 16.4). `apiVersion` is still 1. The `.wasm` file is the same size, 1,059 KB, and `poe2-engine.mjs` is 2.8 KB larger, for addresses above 2 GiB.

### Training

- `engine_threads` in gates and comparisons goes up to 256 instead of 64. A recipe that names neither `engine_threads` nor `engine_hash_mb` plays, records, and fingerprints its matches as before: `train-plan`, `train-validate`, and `train-status` of `pilot`, `run1`, and `run2` print what they printed before ([docs/training-workflow.md](docs/training-workflow.md#threads-and-table-size)).

## 0.9.0 - 2026-12-08 · net run2/g000

The built-in net is unchanged: `run2/g000` (`167376a49b9f`). Several threads can now search one position together, in the native engine (`--threads`) and in the browser package (`createEngine({ threads })`). One thread is the default everywhere, and a search on one thread to a fixed depth or node count gives what it gave in 0.8.0 on a new engine, or after `newgame`; in the browser package that takes `reset()` and the table of 0.8.0 (`hashMb: 16`), since the package's table is now 64 MiB by default, as the native engine's. An engine reused for one position after another no longer slows down as its table fills. Four threads against one thread of the same engine scored 55.0% at 100 ms a move and 53.5% at 1 s a move, about what one thread gets from twice the time. A site can also set the size of the browser engine's table (`hashMb`), reset an engine or dispose of it, and gates and comparisons can set the threads and table size of their engines.

### Engine

- `--threads <n>`, from 1 through 64, has that many threads search each position together, sharing the table and dividing the moves of each node among them. On the development machine, 2, 4, and 8 threads reach a depth of a timed search about 1.5, 2.2, and 3.2 times as fast as one, and an exact result about 1.7, 2.9, and 4.8 times as fast. The calling thread searches the first depth before it starts the others, so a very short search on many threads still finishes a depth. One thread is the default and searches as 0.8.0 did. A search with a node limit runs on one thread whatever `--threads` says, so its result is the same every time, and the engine refuses `--threads` above 1 with `--hash-mb 0` ([docs/api.md](docs/api.md#minimax-command-line)).
- An engine reused for one position after another without `newgame`, as a browser engine is until `reset()`, no longer slows down as its table fills with what earlier searches left. The table records which search stored each entry. A search takes the entries of earlier searches that its root cannot reach as empty slots, and when its root does not continue the previous root it replaces the earlier entries it does reach first and clears the history scores; a full search's score also replaces a deeper reduced one at the same key, which before kept it from storing its own. So a search whose root reaches nothing that earlier searches left now searches exactly as on a new engine, where ten unrelated late positions in a row took 1.95 times the positions of new engines at 64 MiB, and 4.9 times with two lines at 16 MiB as in the browser package of 0.8.0. Positions of one game analyzed forward, backward, or by jumps need fewer positions than new engines, and a depth-limited search between timed searches of the same position on four threads takes 22 to 42 ms instead of 240 to 320 ms (about 43 ms on a new engine). A new engine, and one after `newgame`, searches as before, but positions later in a game can be searched differently, so a game's moves can change: against the engine before the change it scored 49.95% at 100 ms a move (2,000 games) and 52.0% at 1 s (600 games, 95% interval 48.8 to 55.4), both rows of kind `comparison` in `eval/results.csv` ([docs/api.md](docs/api.md#minimax-command-line), [research log](docs/research-log.md)).
- `--version` and the handshake add two lines, `threads <n>` and `hash-bytes <bytes>` (the table's size), and the diagnostics line after each search ends with `threads <n> deferredmoves <n>`, the threads that searched and the moves they put off for one another. A runner that does not know the lines ignores them.
- In games on the balanced holdout book, one engine with four threads against the same engine with one scored 55.0% at 100 ms a move (2,000 games, 1100 to 900, 95% interval 52.5 to 57.6, +51 normalized Elo) and 53.5% at 1 s a move (600 games, 321 to 279, 49.5 to 57.7, +39). Both are rows of kind `comparison` in `eval/results.csv`. One thread given twice the time scored 55.6% at 100 ms ([research log](docs/research-log.md)).
- The search takes about 3% fewer cycles a position in the release build (4.7% fewer instructions): three functions it calls at every node are inlined into it, and it updates the gains a move changes without branches. Results to a fixed depth or node count are unchanged ([research log](docs/research-log.md)).
- `make exact-stress` plays 1,500 games on one engine of the release build and compares every result the search calls exact with a full play-out, once on one thread and once on four; `make release-verify` runs it. `make tsan-check` runs the tests of threads that search together, and a short exactness check on four threads, under ThreadSanitizer ([docs/dev-setup.md](docs/dev-setup.md#thread-sanitizer)).

### Browser package

- The engine file, still `poe2-engine.mjs` with `poe2-engine.wasm`, is built with WebAssembly's threads and with link-time optimization. With one thread, the default, it starts no Worker and runs on any page. With the table of 0.8.0 (`hashMb: 16`) one thread searches 1.10 to 1.13 times the positions a second of 0.8.0 in Chromium 151 and WebKit 26.5, 1.25 to 1.26 times in Firefox 153, and 1.14 times in Node, and a request on a new engine, or after `reset()`, returns what 0.8.0 returned on a new engine; an engine reused without `reset()` can return other moves, evaluations, and `nodes` than 0.8.0's reused engine did, since its table now knows which search stored each entry ([Engine](#engine)). The engine runs in a shared memory, which Firefox 89, Safari 16.4, and Chrome 91 on the desktop make on a page that is not cross-origin isolated too, and, as Chromium's source shows, Chrome on Android from 92 (from 91 on an isolated page); where a browser cannot, `createEngine` rejects with an `EngineLoadError` whose `code` is `"unsupported_browser"` ([docs/wasm.md](docs/wasm.md#browser-support)).
- `createEngine({ threads })`, an integer from 1, has that many threads search each 7x7 position together, as the engine's `--threads` does, and `engine.info.threads` reports them. Each thread after the first is a Worker that runs `poe2-engine.mjs`, which `scriptUrl` names as `wasmUrl` names the `.wasm` file. Threads need a cross-origin isolated page, served with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`; the new `threadSupport()` says how many an engine can have there, up to 16, or why only one, and an engine never has more (`engine.info.maxThreads`). On the development machine 2, 4, and 8 threads reach a depth of a timed search 1.5 to 1.6, 2.2 to 2.3, and 3.0 to 3.1 times as fast as one in Chromium 151, Firefox 153, and WebKit 26.5, and an exact result 1.6 to 1.7, 2.7 to 3.0, and 4.1 to 4.5 times as fast, about what the native engine gets ([docs/wasm.md](docs/wasm.md#speed)).
- `engine.reset()` makes an engine forget what earlier requests searched, so that the next request returns what it returns on a new engine. `engine.dispose()` frees the engine's memory and ends its Workers; afterwards `analyze` returns the error `invalid_request` and `reset` throws, and in Node the process can exit. To change the threads or the table size, dispose of the engine and create another.
- The 7x7 search's table is 64 MiB by default, as the native engine's, where it was 16 MiB through 0.8.0. `createEngine({ hashMb })`, an integer from 1 through 1024, sets the most memory for it: the table takes the largest power of two not above it, and `engine.info.hashMb` reports the size it has. In the larger table one thread searches about 7% fewer positions a second, still 1.03 to 1.06 times those of 0.8.0 in Chromium and WebKit, 1.18 to 1.20 times in Firefox, and 1.03 to 1.09 times in Node, and needs fewer of them as a search gets longer: in Chromium it reaches a depth 2 to 4% later than with 16 MiB in searches of up to 2 s, and 2% and 14% sooner in searches of 5 and 10 s. On 8 threads it reaches one a tenth to a fifth sooner in searches of 2 s. A search to a fixed depth returned the moves and evaluations of the smaller table in all of 65 requests, with other `nodes` in 9 of them and a longer principal variation in 3; a timed search can reach another depth. `createEngine` takes about 15 ms longer, since the engine clears the table. The engine's memory is made as large as its options need, from 80 MiB by default to 1,134 MiB, and never grows; when the browser does not give it, `createEngine` rejects before it downloads anything, with an `EngineLoadError` whose `code` is `"out_of_memory"`, instead of stopping the module ([docs/wasm.md](docs/wasm.md#table-size)).
- When the browser refuses the Workers of the threads, for example because `poe2-engine.mjs` came without `Cross-Origin-Embedder-Policy`, `createEngine` rejects with an `EngineLoadError` whose `code` is `"threads_failed"`. `index.mjs` imports `poe2-engine.mjs` as 0.8.0 did, also where a bundler puts both into a classic Worker, and only the Workers of the threads load the script by its URL. An engine with more than one thread analyzes one position at a time: `analyze` called from `onProgress` returns the error `invalid_request`. `apiVersion` is still 1. The engine file is 1,059 KB (207 KB compressed), up from 577 KB, and the package is 2.93 MB packed, up from 2.86.

### Evaluation

- `poe2_runner eval` records the threads and table size each engine reports in the run's manifest, as `new_threads`, `new_hash_bytes`, `base_threads`, and `base_hash_bytes`; they are `null` for an engine from before 0.9.0. The ledger is unchanged: `new_engine_args` and `base_engine_args` already hold each side's `--threads` and `--hash-mb` ([docs/runner.md](docs/runner.md#eval-mode)).

### Training

- Engine gates and comparisons take `engine_threads` (1 to 64) and `engine_hash_mb`, which set the threads and table size of both engines. They default to the engine's one thread and 64 MiB, and only a setting that differs is passed to the engines, after `--evaluator pattern-gain`, so a recipe that names neither plays, records, and fingerprints its matches as before. `validate` and `run` refuse a match that would search on more threads (`workers` × `engine_threads`) than the machine has logical processors or hold more tables (2 × `workers` × `engine_hash_mb`) than the workflow's memory limit, and authentication checks the threads and table size each engine reported against the recipe ([docs/training-workflow.md](docs/training-workflow.md#threads-and-table-size)).
- The data tool's noisy-search trajectories search one position after another on one engine, so the same seed can now give other positions within them: with searches of 100,000 positions in a 16 MiB table, as in `run2`, about half the samples of a test corpus whose moves were all searched changed, and with 3,000 none did. Labels and the positions of opening books, which are searched after `newgame`, are unchanged.

## 0.8.0 - 2026-12-05 · net run2/g000

The built-in net is unchanged: `run2/g000` (`167376a49b9f`), and a search to a fixed depth or node count gives what it gave in 0.7.0. The net's layer is computed faster: the browser package searches about 1.6 times as many positions a second, and the native release build about 3% more. The browser package now needs a browser with WebAssembly's vector instructions.

### Browser package

- The engine computes the layer of `pattern-gain-v2` nets with WebAssembly's 128-bit vector instructions. With the built-in net `run2/g000` it searches 4.7 to 4.9 million positions a second where 0.7.0 searched 2.8 to 3.1 million: 0.84 to 0.91 of what a `pattern-gain-v1` net searches instead of 0.52 to 0.56 (Chromium 151, WebKit 26.5, and Node 24 on the development machine). Analyses are unchanged, and a site changes nothing to get the speed.
- The package now needs a browser with those instructions: Chrome 91, Firefox 89, Safari 16.4, or later (Node from 16.4). In an older browser `createEngine` rejects with an `EngineLoadError` whose `code` is `"unsupported_browser"`, before it downloads anything ([docs/wasm.md](docs/wasm.md#browser-support)). `apiVersion` is still 1.

### Engine

- The layer of `pattern-gain-v2` has a third implementation, with 128-bit vector instructions, which gives the same values as the other two. A native build uses it where its flags enable SSE4.1.
- A build whose flags enable AVX-512 ranks with the 128-bit code and keeps the 512-bit code for the units' sums. On the development machine (Ryzen 7 7700) the release build searches 2.6 to 3.2% more positions a second with `run2/g000` than 0.7.0 did, with the same results at a fixed node count ([research log](docs/research-log.md)). The 512-bit ranking is kept and tested, and no search runs it.

## 0.7.0 - 2026-12-04 · net run2/g000

The built-in net is unchanged: `run2/g000` (`167376a49b9f`), and the engine plays 7x7 as in 0.6.1. The browser package also analyzes the 5x5 board, which is solved, takes a handicap, and says which evaluations are exact.

### Browser package

- The 5x5 board is analyzed exactly. An engine created with `boardSizes: [5]` loads a table of every position with at most 8 stones (`poe2-table-5x5.bin`, 2.7 MB, in the package and in its `exports`; `tableUrl` names it as `wasmUrl` names the `.wasm` file) and searches later positions to the end of the game. A request with `boardSize: 5` gets one line for each group of moves that turn or mirror into each other, up to 25, each with its exact evaluation ([docs/wasm.md](docs/wasm.md#board-sizes)).
- On the development machine, in Chromium and WebKit, `createEngine` takes 1.2 seconds with the table. A position with at most 7 stones is answered at once, with its best line 0.06 seconds later. The slowest positions, with 8 stones, take 0.45 seconds, and 1.0 at worst.
- `handicapHalfPoints`, from 0 to 1000, on both boards. It defaults to 11, the game's 5.5 points, shifts every evaluation by the same amount, and changes no move.
- `exact` on every result and every line says whether the evaluation is the result of perfect play. On 5x5 it always is. On 7x7 it is when the search reached the end of the game with every move searched in full: of the two reports of a timed search's last depth, the second.
- `engine.info.boardSizes` lists the boards an engine was created with, and `supportedBoardSizes` the boards the package knows. New errors: `unsupported_board_size` and `invalid_handicap` from `analyze`, and `TableLoadError` from `createEngine`.
- A request that names no board size and no handicap returns what 0.6.1 returned, with `exact` added, and `apiVersion` is still 1. `boardSizes` defaults to `[7]`, which downloads nothing new.
- The package is 2.9 MB packed, up from 139 KB; nearly all of that is the table.

### Solved boards

- `engines/solved` solves the 3x3, 4x4, and 5x5 boards: 7, 0, and 8 points for Player 1 before the handicap ([docs/solved-boards.md](docs/solved-boards.md)). It holds an exact search, a builder for the database of every position (162 GB on 5x5), and `poe2_solved_table`, which cuts the table the package ships from that database and reproduces it byte for byte.

## 0.6.1 - 2026-12-04 · net run2/g000

- The built-in net is `run2/g000` (`167376a49b9f`), the first generation of `run2` and the first built-in net of design `pattern-gain-v2`. `run1/g002` taught it: its data is 602,490 positions from 80,000 generated games, all labeled by g002. It beat g002 189-145 over 334 games at 100 ms a move on `holdout-v2` (56.6%, 95% interval 50.6% to 62.9%).
- The engine is the same as in 0.6.0. With this net it searches about 0.89 of the positions a second that it does with `run1/g002`; the gate was played at equal time.

## 0.6.0 - 2026-12-04 · net run1/g002

The built-in net is unchanged: `run1/g002` (`232a3cc37caf`), and it plays as in 0.5.0. The engine can run a second net design, `pattern-gain-v2`. The first net of that design has passed its gate and is not the built-in net.

### Engine

- A second net design, `pattern-gain-v2`: `pattern-gain-v1` plus one layer of 16 units that read the 19 gain features and 12 ranking features of the squares' gains ([docs/nets.md](docs/nets.md#the-layer-of-pattern-gain-v2)). The engine, the inference and data tools, and the browser package load a net of either design, and `--version` lists both.
- The layer is exact integer arithmetic, so every build gives a net the same evaluations: with 512-bit vector instructions where the build's processor has them, and with ordinary code elsewhere, as in the browser package.
- A net with the layer searches about 0.90 of the positions a second that `run1/g002` does. A `pattern-gain-v1` net searches as in 0.5.0: the same moves, scores, and node counts at a fixed node count, at the same speed.

### Training

- Suite `pattern-gain-v2` trains the new design. On `run1`'s g002 data it misses the label by 3.08 points on the validation positions, where the design in use misses by 3.46. Candidate validation, export, and gates take a model of either design.
- A compact recipe can list archived nets of other runs under `[models]`, and a generation's `parent` can name one. That net teaches the generation and is its gate opponent, so a run can begin with a trained generation ([docs/training-workflow.md](docs/training-workflow.md#a-first-generation-with-an-outside-parent)).
- Recipe `run2.toml`: generations of `pattern-gain-v2` with 640,000 positions each, twice `run1`'s. `run1/g002` teaches the first, `run2/g000` (`167376a49b9f`), which beat it 189-145 over 334 games at 100 ms a move on `holdout-v2` (56.6%, 95% interval 50.6% to 62.9%). It is archived in `models/`.
- Repeated positions no longer have to carry equal labels at equal depth, unless the labels are exact. Since 0.5.0 a label search reduces late moves, so a turned or mirrored copy of a position can get a different value at the same depth, and the first data made with 0.5.0 was refused for it: 635 of 602,490 positions, by 1 to 4 points. Labels that reached the end of the game must still agree. One copy is kept by the same fixed order as before, and the corpus check reports the count ([docs/feature-data.md](docs/feature-data.md)).
- A run resumed at a later commit exports features with that commit's data tool. Before, it insisted on the build that made the labels.

## 0.5.0 - 2026-11-19 · net run1/g002

The built-in net is unchanged: `run1/g002` (`232a3cc37caf`). Timed play differs from 0.4.0 only at the end of the game. The other changes are to searches with a node limit, which make training data and opening books, and to the limit a runner match gets by default.

### Engine

- A timed search with the time to search to the end of the game returns the exact result. It searches its last depth a second time with every move at full depth, and keeps the move it already had when the time runs out first. Before, it stopped with time left and could play a move that loses points: in 720 late positions at 100 ms a move it did so 22 times. Now it does 5 times, and never when the second search finishes. At 100 ms a move it beat the previous build 371-331 over 702 games on `holdout-v2` (52.8%, 95% interval 49.5% to 56.4%).
- Searches with a node limit reduce late moves as timed searches do, and look deeper for the same nodes: over 168 positions, 2 plies deeper at 100,000 nodes and nearly 3 at 5M. The same node count takes about 15% longer. The last depth is searched once, in full, so a search that reports it has the exact result. A depth limit turns reductions off, so a search to a fixed depth is unchanged.
- A search to a fixed depth that follows a timed or node-limited search in the same game no longer uses the scores that search stored with late moves reduced. Before, it could return a timed search's inexact score.

### Training

- Generated positions and labels differ from those of 0.4.0, because both come from searches with a node limit. A label that reaches the end of the game is still exact, and more do: with 5M nodes, 699 of 702 late positions against 648. `run1`'s data was made without reductions, so a net taught by this version belongs to a new run.

### Evaluation

- `development-v2` and `holdout-v2` stay the gate books. They regenerate byte for byte only with the 0.4.0 engine ([docs/evaluation.md](docs/evaluation.md)).
- The engine reports how it searches a node budget, as `node-search 2` in `--version` and its handshake. A correction and the books made with it record that number, and `openings generate-balanced` refuses an engine that searches another way, as it refuses another net. A test pins node-limited results to the number, so a change to them has to raise it.
- `poe2_runner eval` asks for 100 ms a move only when it is given no search limit. Before, `--go-nodes` or `--go-depth` alone still carried the 100 ms, so a match meant to be played at equal nodes cut the slower engine's searches short. No recorded result used a depth or node limit.

## 0.4.0 - 2026-11-18 · net run1/g002

The built-in net is unchanged: `run1/g002` (`232a3cc37caf`). With that net, 0.4.0 beat 0.3.2 1,066-934 over 2,000 games at 100 ms a move on the old holdout book (53.3%, 95% interval 51.9% to 54.9%).

### Engine

- The search is about 1.6 times faster and returns the same results. It updates the evaluator's inputs move by move instead of recomputing them at every position, and starts loading a position's table entry before it needs it. Searches to a fixed node count or depth return the same moves, scores, and node counts, every evaluation has the same value, and labels are byte for byte the same. At 100 ms a move it beat the previous build 780-740 over 1,520 games (51.3%, 95% interval 49.6% to 53.1%).
- Timed searches look deeper. At each position the engine searches its first four moves at full depth and tries the rest two plies shallower, searching again in full any move that beats the best so far. Searches to a fixed node count or depth are unchanged, so labels are the same. The depth a timed search reports is that of its first moves; later moves may have been searched less deeply. At 100 ms a move it beat the previous build 204-182 over 386 games (52.8%, 95% interval 50.3% to 56.3%).

### Evaluation

- Balanced opening books `eval/openings/development-v2.txt` and `eval/openings/holdout-v2.txt`, about 4,000 openings each. An opening is kept only when a 200,000-node search, corrected for each opening length from match results, predicts a result within 2 points of even. Between the same two engines over 4,000 games, the share of opening pairs that one engine won outright rose from 9% on the old development book to 32%, and the first player's win rate fell from 60% to 51%. `poe2_runner openings fit-balance` refits the correction and `openings generate-balanced` regenerates the books byte for byte ([docs/evaluation.md](docs/evaluation.md)).
- `make eval-gate`, `make eval-smoke`, and training recipes that name no book use the balanced books by default, with the gate's alternative unchanged at 20 normalized Elo; `run1` keeps the books its recipe names. A score on the balanced books cannot be compared with a score on the old ones. Every gate result in this release and before it was played on the old ones.
- `models/index.csv` and `models/comparisons.csv` name the opening book of each result, as the ledger does.
- A release with more than one gated change records one fixed-length comparison against the previous release in the ledger, with kind `comparison`.

## 0.3.2 - 2026-11-17 · net run1/g002

- The built-in net is `run1/g002` (`232a3cc37caf`), the second generation of `run1`. `run1/g001` taught it: its data is 303,534 positions from 40,000 generated games, all labeled by g001. It beat g001 204-182 over 386 games at 100 ms a move (52.8%, 95% interval 50.3% to 56.3%).
- The engine is the same as in 0.3.1.

## 0.3.1 - 2026-11-17 · net run1/g001

- The built-in net is `run1/g001` (`8e39040c1537`), the first generation of `run1`. v0.2 taught it: its data is 302,842 positions from 40,000 generated games, all labeled by v0.2. It beat v0.2 90-46 over 136 games at 100 ms a move (66.2%, 95% interval 58.3% to 75.7%).
- The engine is the same as in 0.3.0.

## 0.3.0 - 2026-11-17 · net run1/g000

The built-in net is unchanged: `run1/g000` (`633309adb322`) is v0.2.

### Engine

- Nets are files. The engine has one built in and loads another with `--net <file>`, as do the inference and data tools. `poe2_minimax --version` and the protocol handshake report the engine version, the designs it supports, and the net in use ([docs/nets.md](docs/nets.md)).
- 0.3.0 evaluates every position as 0.2.0 does and searches as fast. Over 2,000 games at 100 ms a move against the previous engine, both playing v0.2, it scored 50.1% (95% interval 49.6% to 50.7%).
- The browser package loads a net from bytes with `createEngine({ net })`, reports its version and net as `engine.info`, and searches about 3% faster.
- Removed: the compiled-in model header, the `POE2_MINIMAX_MODEL_HEADER` build option, and `tools/export_minimax_pattern_gain.py`.

### Training

- A run is a chain of generations written as a short recipe. Each generation is taught by its parent and must beat it in a gate before the next one starts ([docs/training-workflow.md](docs/training-workflow.md)).
- Optional: comparisons between any two nets of a recipe, training on several generations' data, and a lookup training method that is faster and needs far less memory.
- A run recovers from a pause, a crash, or a power loss when the same command is rerun, keeps working when the repository is moved, and refuses work that will not fit in memory.
- Every gated net is archived in `models/` with its lineage and training record. `poe2-train handoff --apply` installs a gate winner as the built-in net and raises the last version number.

## 0.2.0 - 2026-08-18

- Add a new `pattern-gain` evaluator which adds learned line-pattern and marginal-gain-summary residuals to the exact two-ply-closure baseline while retaining exact terminal and two-empty evaluation.
- Add deterministic position generation, labeling, feature export, offline training, quantization, and C++/Python parity tooling for the learned model.
- Add descriptive evaluator options: `static`, `two-ply-closure`, and `pattern-gain`.

### Pattern-gain training results

The architecture was selected on the earlier 80k development corpus, then retrained from scratch on the new corpus with seed `20260818`.

| Corpus accounting | Positions |
|---|---:|
| Raw generated | 320,000 |
| Duplicates removed | 16,401 |
| Unique train | 189,246 |
| Unique validation | 74,157 |
| Initial held-out test | 40,196 |
| Earlier-development overlaps excluded from test | 217 |
| Final sealed test | 39,979 |

The selected combined model has 5,293 parameters and uses the checkpoint from step 850. It uses line knots at plies `0/28/49`, gain knots at `0/12/24/36/49`, Huber delta 8, and L2 strength `1e-4`. The shipped fixed-point model uses five fractional bits (scale 32).

| Evaluator | Validation MAE | Final-test MAE | Final-test RMSE | Final-test sign accuracy |
|---|---:|---:|---:|---:|
| Two-ply closure | — | 18.908 | 25.114 | 75.39% |
| Gain-summary control | 7.400 | 7.836 | 10.511 | 90.68% |
| Line-only fallback | 5.383 | — | — | — |
| Combined float model | 4.443 | 4.946 | 6.634 | 94.14% |
| Combined scale-32 model (shipped) | 4.429 | 4.940 | 6.643 | 93.43% |

On the sealed test, the combined float model reduced MAE by 73.84% versus two-ply closure and by 36.88% versus the gain-summary control.

In a paired 100 ms/move gate against the `v0.1` engine baseline (`000053-96a4b598a45e`), the `v0.2` candidate (`000072-1f8162e8fd16`) scored 91.7% (77–7 over 84 games from 42 side-swapped openings). The 95% paired confidence sequence was 78.9%–98.2%, and the normalized-Elo GSPRT stopped with `accept_alt`.

## 0.1.0 - 2026-08-13

- Add the browser WebAssembly engine package.
- Add Multi-PV analysis and progress streaming.
