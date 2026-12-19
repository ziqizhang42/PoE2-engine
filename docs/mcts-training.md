# MCTS Training Runs

MCTS's nets ([mcts.md](mcts.md#puct)) are trained by `poe2-train`, the tool that trains
minimax's ([training-workflow.md](training-workflow.md)), from recipes of their own. A recipe
whose `[run]` names `engine = "mcts"` is an MCTS run: the same commands, run folder, crash
recovery, and ledger, with stages that play self-play games instead of labeling positions.

```bash
make train-plan TRAIN_CONFIG=training/minimax/recipes/mcts1.toml
make train-validate TRAIN_CONFIG=training/minimax/recipes/mcts1.toml
make train-status TRAIN_CONFIG=training/minimax/recipes/mcts1.toml
make train-run TRAIN_CONFIG=training/minimax/recipes/mcts1.toml
cd training/minimax && uv run --frozen poe2-train promote-gate \
  --config recipes/mcts1.toml g000 --apply
```

`plan`, `validate`, and `status` are read-only. `run` needs a clean, committed worktree and a
tracked recipe, as a minimax run does, and plays the generations in order. `iteration`,
`comparison`, and `record-comparison` are minimax's alone. `handoff` installs a gate winner as
`poe2_mcts`'s built-in net ([Promotion](#promotion)).
`recipes/mcts-smoke.toml` runs every stage in a few minutes, most of them building the gate's
engine and running its tests.

## Recipes

```toml
schema_version = 1

[run]
engine = "mcts"
name = "mcts1"
output_dir = "build/training-runs/mcts1"
build_preset = "release"

[defaults.selfplay]
games = 10000
simulations = 2000

[defaults.search]
puct = 1.0

[[generations]]
name = "g000"
parent = "playouts"
seed = 1

[[generations]]
name = "g001"
parent = "g000"
seed = 2
```

Each generation names its `parent` and the `seed` of its self-play games. The parent plays the
generation's games and is its gate opponent. `playouts` is the MCTS before nets of its own
(UCB1 with random playouts and its default constant, 0.5), which is no file; every other parent
is an earlier generation of the recipe, whose net is used straight from the run folder, or an
archived net of another run (below). A generation starts only once its parent's gate decided
`accept_alt`; otherwise the run ends normally and names the generations it did not start. To
continue after a loss, append a generation whose parent is an earlier winner.

A new run can start from a net another run trained. `[models]` names MCTS nets that
`promote-gate` archived under `models/`, each by a name of the recipe's own, and a generation
whose `parent` is one of those names is taught by that file and gated against it:

```toml
[models]
mcts2-g000 = "candidate-sha256-d88c80ac0089b6872d029b157ef290c3b58201fd27466c3317ea8b1c8d4e9aa0"

[[generations]]
name = "g000"
parent = "mcts2-g000"
seed = 1
```

Loading the recipe checks that the net and its record are archived, that the record is an MCTS
net's, and that the file's SHA-256 is the one its model ID names; the workflow checks the file
again each time it uses it. An archived net already won its own gate, so its children start
without one in this run. It plays the generation's games and its gate with the generation's
`[search]` settings, as a parent of the same run does. Its model ID, not the recipe's name for
it, enters the fingerprints of the generation's self-play and gate, and the net's own name
(`mcts2/g000`) is the teacher and parent its child's net and records name, and the base of the
child's row in `models/mcts-index.csv`. Since its gate plays the archived file, a child that wins
it beat that net, so if the net is the built-in one the child may replace it by `handoff`.

The tables under `[defaults]` hold settings every generation shares, and a generation's own
tables of the same names override them key by key:

| Table | Key | Default | Meaning |
|---|---|---|---|
| `selfplay` | `games` | 10000 | games of the corpus |
| | `simulations` | 2000 | simulations of each move's search |
| | `temperature_plies` | 12 | plies whose move is drawn in proportion to the visits |
| | `workers` | 6 | threads that play games; not fingerprinted, since it changes no byte |
| | `chunk_games` | 1000 | games of one chunk, the unit a stopped run resumes from |
| | `tree_mb` | 64 | the search's tree memory |
| | `handicap_min_half_points`, `handicap_max_half_points` | 11, 11 | the range each game's handicap is drawn from ([mcts-data.md](mcts-data.md#handicaps)) |
| | `start_plies` | 0 | each game first plays unrecorded moves, as many as a draw from 0 through this gives, by the start mix ([mcts-data.md](mcts-data.md#games)) |
| | `start_mix` | `position-sources` | who plays the start plies: minimax's position sources, or `engines` (fast MCTS, minimax, `pattern-gain`, random playouts, random moves), which needs `start_plies` |
| | `handicap_core_percent`, `handicap_core_min_half_points`, `handicap_core_max_half_points` | 0, 0, 0 | the share of games whose handicap is drawn from a core within the range; the others draw from outside it ([mcts-data.md](mcts-data.md#handicaps)) |
| | `fast_simulations` | 0 | playout caps: with a value, moves that are not drawn to be full searches are unrecorded searches of these simulations ([mcts-data.md](mcts-data.md#playout-caps)) |
| | `full_search_percent_close`, `full_search_percent_decided`, `decided_root_value` | 50, 10, 0.15 | the chances of a full search after a close and a decided root value, and where decided begins |
| | `fast_temperature` | 1.0 | a fast search's move is drawn in proportion to visits^(1 / this) before `temperature_plies` |
| | `root_noise_weight`, `root_noise_alpha` | 0, 10.83 | Dirichlet noise at full searches' roots ([mcts-data.md](mcts-data.md#root-exploration)) |
| | `forced_playouts` | 0 | forced playouts at full searches' roots, with policy target pruning |
| | `root_first_play_reduction` | unset | the first-play reduction of full searches' roots, in place of `[search]`'s |
| | `start_source_weights` | `[800, 75, 50, 50, 25]` | the weights of the engines' start mix, in the order above ([mcts-data.md](mcts-data.md#games)) |
| | `start_search_simulations`, `start_search_temperature` | 200, 1.2 | the engines' start search: its simulations (0 draws from the net's policy) and temperature |
| | `start_search_noise_weight`, `start_search_first_play_reduction` | 0, unset | Dirichlet noise at the start search's root, with `root_noise_alpha`, and its root's first-play reduction |
| | `move_visits` | `target` | the visits a full search's move is drawn from: the recorded target, or `raw` ([mcts-data.md](mcts-data.md#temperature)) |
| | `late_temperature`, `late_temperature_halflife`, `late_temperature_positions` | 0, 0, `all` | the temperature of moves from `temperature_plies` on, decaying to it from 1 with a half-life in plies (`close` applies it only while the root value is close, playing the most visited in decided positions); 0 plays the most visited |
| `search` | `selection` | `puct` | how a net searches, in self-play and in gates: `puct` with its priors and values, or `ucb1` with its values ([mcts.md](mcts.md#search)) |
| | `puct` | 1.0 | PUCT's constant |
| | `first_play_reduction` | 0 | PUCT's first-play reduction. 0 omits the flag, so self-play uses none and the engine uses its [play defaults](mcts.md#puct) for the net. Self-play always uses policy temperature 1. |
| | `match_first_play_reduction` | unset | override the reduction in candidate checks and for both gate players, including an explicit 0 |
| | `match_policy_temperature` | unset | set the positive policy temperature in candidate checks and for both gate players. When unset each engine uses its play default. |
| | `exploration` | 0.5 | UCB1's constant |
| `training` | `design` | `mcts-v0` | the net's design ([mcts.md](mcts.md#nets)) |
| | `l2` | `[1e-6, 1e-4, 1e-2]` | L2 strengths tried; validation loss picks one |
| | `max_iterations` | 500 | L-BFGS iterations of each fit |
| | `threads` | 8 | PyTorch threads |
| | `window` | 1 | the generation's own games and those of up to `window` - 1 ancestors ([Window](#window)) |
| | `policy_weighting` | `count` | for v4 and v5, weight policy examples by occurrences (`count`) or once per merged position (`uniform`) |
| | `value_weighting` | `count` | from v3 onward, weight value examples by occurrences (`count`) or once per merged position (`uniform`) |
| | `freeze_parent_value` | false | for v4 and v5, copy the parent's NNUE value and train only the policy |
| | `value_root_weight` | 0.0 | from `mcts-v3` onward, the share of the teacher's `root_value` blended with the game's result `(1 - w) * result + w * root_value` for value training |
| `candidate_validation` | `samples` | 2048 | test positions compared with the engine |
| | `benchmark_iterations` | 100 | passes of the inference benchmark |
| | `search_positions` | 16 | openings searched twice with the net |
| | `search_nodes` | 2000 | simulations of each of those searches |
| | `opening_book` | `eval/openings/development-v2.txt` | the openings it searches |
| `engine_gate` | `opening_book` | `eval/openings/holdout-v2.txt` | the gate's openings |
| | `handicap_half_points` | 11 | the handicap the gate plays to, 5.5 points, as every recipe before 0.18 did ([training-workflow.md](training-workflow.md#handicap)) |
| | `games`, `workers`, `go_movetime_ms`, ... | 2000, 6, 100, ... | as a minimax gate's ([evaluation.md](evaluation.md#mcts-gates)) |

Self-play by `playouts` uses no search table, so a change to `[defaults.search]` changes only
the stages where a net searches: every candidate and gate, and the self-play of generations
taught by a net. The `match_*` settings affect only candidate checks and gates. A recipe
may not set the constants of the selection it does not use. The settings added after
`mcts1` (`selection`, `exploration`, both match settings, `design`, `policy_weighting`,
`freeze_parent_value`, `value_weighting`, the `mcts-v3` value training
settings `value_epochs`, `value_batch_size`, `value_lr`, `value_weight_decay`, `value_seed`,
`value_root_weight`, and `device`, the gate's `handicap_half_points`, self-play's handicap range,
which enters both as a
pair, and `start_plies`) enter fingerprints and records only when they differ from their defaults,
so `mcts1` through `mcts4` keep their own; `window` enters as the generations it adds
([Window](#window)). The self-play settings from `start_mix` on come in groups, each turned on by
its first setting (`start_mix` other than `position-sources`, a `handicap_core_percent` or
`fast_simulations` above 0, `root_noise_weight` or `forced_playouts` above 0, or a
`root_first_play_reduction`); a group that is off enters no fingerprint, command, or corpus, and a
recipe that sets another setting of a group that is off is refused. Each setting from
`start_source_weights` on is a group of its own, on when it differs from its default, and
`root_noise_alpha` is on with either noise. Root exploration, and a start search that explores its
root or reads the policy, need a parent with a net and `selection = "puct"`; the start settings
need `start_mix = "engines"`.

For `mcts-v1` and `mcts-v2`, training standardizes the 19 gain summaries by their count-weighted mean and
spread over the train split, so that one L2 strength suits summaries of every range, and turns
the fitted weights back into weights on the summaries themselves, moving the means into the
intercepts; the report records the standardization.

For `mcts-v3`, the policy head (`square_class`, `own_gain`, `opponent_gain`, `policy_line`) is fit
by the same chunked L-BFGS over `l2`, selecting `l2` by validation policy cross-entropy, while the
NNUE value head is trained with mini-batch AdamW and cosine annealing (on the GPU when available,
or CPU via `--device cpu`), standardizing both the 19 gain summaries and 12 ranking features over
the training window, selecting `value_weight_decay` and the best epoch by validation value log
loss, and folding both standardizations and the low-rank ply embedding (`49 × 8 → 64`) into the
raw-integer `w1_board` and `b1_ply` tables before quantizing. Sealed evaluation (`mcts_candidate`)
and reported quantized metrics evaluate the exact integer `mcts-v3` tables.

For `mcts-v4`, training first fits `mcts-v3`'s two heads as above, then trains the policy residual
([mcts.md](mcts.md#mcts-v4)) together with the linear policy, starting from the fitted policy,
against the integer `a1` of the quantized value net: AdamW over the train window, the linear policy
at `--residual-linear-lr` (3e-4) without weight decay and the residual at `--residual-lr` (2e-3)
with `--residual-weight-decay` (1e-4), a one-cycle schedule, batches of `--residual-batch-size`
(4,096), `--residual-epochs` (10) epochs, keeping the epoch of least validation policy
cross-entropy (`--residual-seed`, 0, seeds it). The residual's first layer is linear in 32-value
pattern embeddings, so it folds into one row per marked pattern before the rows and the layer are
quantized to the file's bounds. The report records the residual settings, the gains' scale, and
each epoch's losses (`residual_fit`). Recipes do not set the residual settings, so a recipe with
`design = "mcts-v4"` trains with these defaults.

With `design = "mcts-v5"` the [additional policy layer](mcts.md#mcts-v5) trains
alongside the residual with the same optimizer settings. Its output weights start
at zero. Only legal moves contribute to the sum over neighboring squares. The
value tables stay frozen throughout the policy fit. The recipe
[`mcts10.toml`](../training/minimax/recipes/mcts10.toml) starts from the archived
`mcts9/g000` teacher and generates 60,000 games in its first window.

A residual policy can also train with `policy_weighting = "uniform"`. Each
merged board and handicap gets one vote per corpus both in the linear fit
and in the residual fit. The visits of all occurrences still determine the
target distribution. Separate corpora in a window can each contribute a vote
for the same position. Validation, test and reported quantized metrics keep
their occurrence weights.

For an NNUE value, `value_weighting = "uniform"` gives each merged training
row the same weight in the value loss. All occurrences still contribute to the
target averages and to feature standardization. The standalone flag is
`--value-weighting uniform`. The [mcts12 recipe](../training/minimax/recipes/mcts12.toml)
sets both heads to `uniform`. In training reports the two head settings override
the base `weighting = "count"` for fitting only. Omitted settings inherit
the base weighting.

With `freeze_parent_value = true`, the trainer copies all nine integer
tables of the parent's NNUE value, including the features the policy sees.
The parent must be an `mcts-v3` or later net. Leave value fit settings at
their defaults. The training report records the parent file's SHA-256 and
validation checks the copied tables in both the report and the candidate.
The standalone trainer takes `--policy-weighting uniform` and
`--frozen-value-net FILE`. The [mcts11 recipe](../training/minimax/recipes/mcts11.toml)
combines both options. It pins separate match settings for candidate checks
and for both gate players while keeping the same teacher search as `mcts10`.

## Window

`window = n` trains a generation on its own corpus and those of up to n - 1 ancestors along its
parent chain that the recipe trained, newest first, as minimax's `window` does
([training-workflow.md](training-workflow.md)). A corpus holds the games of its generation's
parent, so with `window = 3` `g002` adds the corpora of `g001` and `g000`, the games of `g000` and
of `playouts`, to its own, `g001`'s. The chain ends at `playouts` and at an archived net, which
have no corpus in the run folder, and it follows parents only, so a sibling that lost its gate is
never in it.

The trainer adds each earlier corpus's train split to the generation's own: every record counts
as often as its games reached it, so a position in several corpora counts once in each, with
each one's visits and results, much as if the window's games were one corpus. Net A of the
[research log](research-log.md)'s 2026-12-11 entry was trained so by hand. Validation, which picks the L2
strength, the candidate's checks, and every reported metric use the generation's own corpus
alone. The data tool splits positions by their stones alone ([mcts-data.md](mcts-data.md#merging-and-splits)),
so no earlier train position is one the generation holds out, and the trainer refuses a window
in which one is. For `mcts-v1` and `mcts-v2`, the standardization of the gain summaries is over
the whole window's train records.

The trainer keeps every train record of the window in memory, in a compact form
([Memory](#memory)), and estimates nothing first: an `mcts-v2` fit peaks at about 2.2 GiB on one
10,000-game corpus and 4.4 GiB on three. The workflow's memory limit, the machine's memory less
4 GiB, stops a window that does not fit.

The training stage's fingerprint names the generations the window adds and not `window` itself,
so a window that adds none, as for a generation taught by `playouts` or an archived net, keeps
its fingerprint, and `window` can go in `[defaults.training]` of a run whose first generation has
started. The training report and the archived net's record list the earlier corpora under
`earlier_features`: each one's corpus ID and manifest digests, and the train records it added.
`mcts_training` takes them as `--earlier-features <directory>`, once each.

## Memory

`mcts_training` builds each train and validation record's inputs once, 8,192 records at a time
(`CHUNK_RECORDS`), and keeps them as small numbers: gains as 16-bit integers, visits as the
features' 32-bit counts with each record's total, line orbits as 32-bit integers, the gain
summaries, which are integers, as 32-bit floats, and `mcts-v2`'s policy line matrices with 32-bit
indices. The model turns them into float64 as it reads them. Each evaluation of the loss
differentiates one chunk at a time with respect to a detached copy of the model's parameters, adds
the chunks' gradients, and carries their sum back to the fitted parameters once, so only one
chunk's intermediates exist at a time; metrics are summed over the chunks the same way. Parameters,
losses, and gradients are float64 throughout, as the strong-Wolfe line search of L-BFGS needs.
Earlier corpora are read one at a time, and no records are kept once their inputs are built.

The loss and gradient are those of the trainer of 0.21.0, which read all records at once, but for
the order of float64 sums: on `mcts4/g000`'s train split, at the parameters recorded for
`mcts1/g000` (`mcts-v0`), `mcts3/g000` (`mcts-v1`), and `mcts4/g000` (`mcts-v2`), the two give the
same loss to 4e-16 and the same gradient to 4e-14, relative. Every fit stops at its 500
iterations without converging, so that difference in rounding takes L-BFGS along another path,
and the net it fits differs from the old trainer's though its losses do not. With their recipes'
settings on their own features, the trainer fitted nets for `mcts1/g000`, `mcts3/g000`, and
`mcts4/g000` that chose the L2 the recorded ones chose, whose losses on the train and validation
splits are within 2.5e-4 of the recorded ones, either way, and whose integers differ from the
recorded nets' in 120 of 182 (by up to 47, in units of 2^-10), 3,479 of 5,425 (up to 505), and
16,775 of 30,436 (up to 765). The old trainer is as sensitive: it fits `mcts4/g000`'s recorded
net again exactly, but given the same records in reverse order, the same loss summed in another
order, its fit at L2 1e-6 differs from the recorded one in 14,231 of the 30,436 integers, by up
to 325, with losses within 1e-4. Rounding to integers also settles near-ties between squares
differently: the new `mcts-v1` net agrees with the most visited move on 0.4879 of the validation
positions and the recorded one on 0.4930, though their fits agreed on 0.4883 and 0.4885.

A full training of `mcts4/g000` (three fits of 500 iterations) took 20 minutes and peaked at
2.3 GiB, where the old trainer took 35 minutes and peaked at 5.5 GiB; those of `mcts3/g000` and
`mcts1/g000` took 19 and 3 minutes and peaked at 1.6 and 1.5 GiB.

Peak memory and the time of an evaluation of the loss and gradient, over 20 L-BFGS iterations (23
or 24 evaluations) on 8 threads, on the train split of `mcts4/g000`'s features (341,625 records)
and on a window of three copies of it, before and after the change (2026-12-16):

| Design | Window | Peak RSS before | after | Seconds an evaluation before | after |
|---|---|---|---|---|---|
| `mcts-v0` | 1 | 2.23 GiB | 1.38 GiB | 0.341 | 0.111 |
| `mcts-v0` | 3 | 4.42 GiB | 1.86 GiB | 0.980 | 0.305 |
| `mcts-v1` | 1 | 2.63 GiB | 1.48 GiB | 1.185 | 0.722 |
| `mcts-v1` | 3 | 5.60 GiB | 2.12 GiB | 3.617 | 2.134 |
| `mcts-v2` | 1 | 5.25 GiB | 2.22 GiB | 1.287 | 0.749 |
| `mcts-v2` | 3 | 13.99 GiB | 4.40 GiB | 3.848 | 2.229 |

About 0.9 GiB of each peak is the process with PyTorch loaded. A train record keeps about 0.5 KB
for `mcts-v0`, 0.8 KB for `mcts-v1`, and 3.0 KB for `mcts-v2`, of which 2.2 KB are the policy line
matrix and its transpose. Of chunks from 2,048 to 65,536 records, 8,192 made every design's evaluations
about the fastest; `mcts-v0`'s took 0.106 s at 8,192 and 0.182 s at 32,768, presumably because a
chunk's intermediates, 3 MB each, stay in the processors' caches. Before the change, `mcts-v2`
peaked while it built its policy line matrices from every record at once. In `mcts-v1` and
`mcts-v2`, most of an evaluation is the backward pass of the line orbits' `embedding_bag`, which
`mcts-v0` does without (0.11 s against 0.72 s).

## Stages

Each generation runs six stages, each a create-only artifact under the run folder:

| Stage | Artifact | What it does |
|---|---|---|
| `selfplay:<g>:chunk:<begin>-<end>` | `datasets/<g>/chunks/chunk-…` | plays games [begin, end) ([mcts-data.md](mcts-data.md)) |
| `selfplay:<g>:corpus` | `datasets/<g>/corpus` | merges the chunks by position and splits them |
| `selfplay:<g>:features` | `datasets/<g>/features` | each position's stones, gains, margin, visits, and results ([mcts-data.md](mcts-data.md)) |
| `iteration:<g>:training` | `iterations/<g>/training` | fits the net on the train split, and its window's (`poe2_training.mcts_training`) |
| `iteration:<g>:candidate` | `iterations/<g>/candidate` | exports and checks the net |
| `iteration:<g>:engine-gate` | `iterations/<g>/engine-gate` | plays the net against its parent's |

The corpus is named `<run>-<generation>` (`mcts1-g000`) and the net `<run>/<generation>`. The run
builds `poe2_mcts_data`, `poe2_mcts_infer`, and `poe2_mcts` once an invocation in
`build/<preset>` of the run folder, at the run's commit. A corpus takes chunks from one build
only, so a generation whose chunks were begun at one commit must be finished at that commit.

The candidate stage writes the net with its lineage (`teacher`, `parent`, the corpus and its
digest, and the training report's digest) and refuses it unless:

- the engine's inference tool gives the same integer outputs as Python on test positions, and
  on every turn and mirror of some of them the same outputs turned;
- each test position's recorded gains and margin are those the rules give
  ([rules.md](rules.md));
- the engine, searching openings with the net twice, gives the same legal moves both times.

Its report keeps the net's sealed test metrics, the inference benchmark, and the searches'
simulations a second.

The gate builds the run's commit once, runs its tests, and plays the candidate's net against
the parent's on that build, or against `playouts` with no net, with kind
`mcts-training-gate`. It plays `playouts` as `poe2_mcts --selection ucb1 --value playout`. The
gates of `mcts1/g000` and `mcts2/g000` were recorded while random playouts were the engine's
default and passed it no arguments, and their records keep that.

## Promotion

`promote-gate <generation>` previews, and with `--apply` records, one generation's gate,
whatever it decided. It authenticates every artifact of the generation again, then writes:

- the gate's row in `eval/results.csv`, kind `mcts-training-gate`, which does not count toward
  minimax's champion or the current MCTS (the newest accepted `mcts-gate` row);
- the net as `models/candidate-sha256-<digest>.poe2net`, beside minimax's, and a record of it
  (`.json`, schema `poe2-archived-mcts-model`): its lineage, its self-play and search settings,
  its training, the earlier corpora its window added, its validation and test metrics, and its
  benchmarks;
- one row in `models/mcts-index.csv`, MCTS's counterpart of `models/index.csv`. Its `puct`
  column is empty for a run that searches by UCB1, whose constant is in the model's record, and
  its last, `handicap_half_points`, names the handicap the gate was played to (11 in the rows
  from before the column, all played to 5.5 points).

A generation taught by an earlier one is promoted after it. Record each in its own commit, as
a minimax gate is: `record mcts-training-gate result for mcts1/g000 vs playouts`.

`handoff <generation>` previews, and with `--apply` makes, the generation's net `poe2_mcts`'s
built-in net, `engines/mcts/nets/default.poe2net`, as minimax's `handoff` installs minimax's
([training-workflow.md](training-workflow.md#candidate-handoff)). It authenticates the generation
again and refuses a net whose gate did not decide `accept_alt`, whose gate is not recorded, or,
once a built-in net is installed, whose gate did not play that net, so each built-in net won its
gate against the one before it. With `--apply` it needs a clean, committed worktree, writes the
file, and raises the patch version in `CMakeLists.txt`, so each engine version has one built-in
net of each engine. Commit what it wrote: `install mcts2/g000 as the built-in mcts net`.

It also adds the net to the browser package, as minimax's adds a net to `wasm/nets.csv`: its row
at the top of `wasm/mcts-nets.csv`, which it refuses unless the net's gate beat the net at the
top (or, for the first, MCTS with random playouts), and its line in
`wasm/tests/mcts_net_searches.txt`, a new `poe2_mcts`'s search with the net of the file's
position to 20,000 visits on one thread. For that line it builds `poe2_mcts` at the current
commit in `build/by-commit/<build-id>/<preset>`, logged in `logs/handoff-<generation>/`. The
preview shows the row (`package_row`), anything that prevents it (`package_problem`), and whether
the line is recorded (`package_search_recorded`), and builds nothing. `mcts2/g000`'s row and line
were written by hand in 0.17.0, before handoff wrote them.
