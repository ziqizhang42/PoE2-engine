# MCTS self-play data

MCTS's nets learn from games the engine plays against itself: at every move, the visits its
search gave each move and, once the game is over, its result. `poe2_mcts_data` (in the build's
`runner/` folder) makes that data in three stages, each a create-only artifact:

```bash
# Games [0, 1000) of a corpus of 10,000, on 6 threads.
poe2_mcts_data selfplay-chunk --corpus-id mcts1-g000 --seed 20261210 --games 10000 \
  --simulations 2000 --temperature-plies 12 --game-begin 0 --game-end 1000 --workers 6 \
  --output-dir chunks/chunk-000000000-000001000 -- --tree-mb 64

# Every chunk of the corpus, merged by position.
poe2_mcts_data selfplay-assemble --corpus-id mcts1-g000 --seed 20261210 --games 10000 \
  --simulations 2000 --temperature-plies 12 --chunks chunks --output-dir corpus -- --tree-mb 64

poe2_mcts_data features --corpus corpus --output-dir features
```

The options after `--` are `poe2_mcts`'s ([mcts.md](mcts.md#options)) and pick the search that
plays both sides. Their defaults are not the engine's: without them, UCB1 with random playouts,
which teach a first net; with `--selection puct --value net --net <file>`, PUCT with an MCTS net.
`--value net` without `--net` reads `poe2_mcts`'s built-in net, which through 0.16.0 was
minimax's.

## Games

Every game ends with the board full, and is recorded from the empty board unless it has start
plies (below). Games are played and judged to Player 2's handicap of 5.5 points by default, the
game's through 0.17 and the one every MCTS net so far learned from, not to the game's 7 points;
[Handicaps](#handicaps) draws each game's handicap from a range instead. Each recorded move is a search of `--simulations` simulations. Before ply `--temperature-plies` the move is drawn in proportion to
the root's visits; from then on it is the most visited, unless a [late temperature](#temperature)
draws it. With [playout caps](#playout-caps), only
some moves are such searches and recorded. Game `g` draws its moves from SplitMix64
seeded with a mix of the corpus seed and `g`, and a search's result depends only on its position
and settings ([mcts.md](mcts.md#limits)), so a game is the same whatever thread plays it and
whatever chunk it is in. The data of a corpus is the same byte for byte for any number of workers
and any chunking; the tests hold both.

Training self-play keeps the root moves in visit order, including for exploration, pruning
the policy target and sampling moves. The [PUCT penalty](mcts.md#puct) used for matches
and analysis does not affect these games.

With `--start-plies n` (0, the default, starts every game from the empty board), a game first
plays a number of moves drawn uniformly from 0 through n, the first number its random numbers
give, and records none of them; the search then plays and records the rest, and every recorded
position gets the result of that play. One player, drawn for the game, makes the unrecorded
moves, in the mix of minimax's position sources ([position-source.md](position-source.md#what-is-sampled)):
uniformly random moves in 30% of games, the largest immediate gain in 20%, that gain less the
opponent's best gain on another square in 20%, and in 30% the self-play search with 15% of its
moves random; ties are drawn at random. So a corpus holds positions that the search's own play
does not reach, each labeled by what the search makes of it. Assembly checks that each game's
records begin at its start ply. The settings name `start_plies` only when it is not 0, so a
corpus made before it existed keeps its settings.

With `--start-mix engines` (`position-sources`, the mix above, is the default), the player of the
start plies is drawn from engines instead, by these weights in 1,000:

| Weight | Player | Each move |
|---|---|---|
| 800 | the self-play search, 200 simulations (settings below) | drawn in proportion to visits^(1 / 1.2) |
| 75 | minimax with its built-in net, 3,000 nodes, the best 5 lines, from an empty 1 MiB table | a line drawn by softmax of its score at temperature 2 half-points, then one of its equivalent moves uniformly |
| 50 | minimax's `pattern-gain` evaluation of the position after each move, with its built-in net | drawn by softmax of the side to move's score at temperature 2 half-points |
| 50 | UCB1 with random playouts, 400 simulations, a 4 MiB tree | drawn in proportion to visits^(1 / 1.2) |
| 25 | uniformly random | |

The source is the second number the game's random numbers give, after the start ply, and every
move it makes draws from the game's numbers too, so the games stay the same for any workers and
chunking. The settings then name `start_mix=engines` and `start_net`, the SHA-256 of the minimax
net the build has built in, so a corpus records which minimax played its starts. The engines' mix
needs start plies.

`--start-source-weights a,b,c,d,e` replaces the weights, in the table's order; a weight of 0 leaves
a player out, and they sum to 1 through 1,000,000. Four settings change the self-play search's
starts, and the playouts keep theirs:

- `--start-search-simulations n` (200); 0 draws each move from the net's policy instead, in
  proportion to prior^(1 / the temperature), a softmax of its integer logits;
- `--start-search-temperature t` (1.2);
- `--start-search-noise-weight w` (0): Dirichlet noise at the search's root, as at a full
  search's ([Root exploration](#root-exploration)), with the same `--root-noise-alpha`;
- `--start-search-first-play-reduction r` (unset): a first-play reduction of the root's own.

Noise and a reduction need PUCT on one thread, and the policy needs PUCT's net and neither. The
settings name each only when it differs from its default, and `root_noise_alpha` with the start
search's noise when full searches have none. Weights of 625, 150, 100, 100, and 25 with a start
search at temperature 2, noise 0.25, and a root reduction of 0 spread `mcts6`'s games the most of
those tried ([research log](research-log.md), 2026-12-17).

## Handicaps

With `--handicap-min-half-points a --handicap-max-half-points b` (0 to 100, `a` no larger than `b`;
both 11 by default), each game is played to a handicap drawn uniformly from `a` through `b`
half-points: its searches play to it, and its final margins and results are judged by it, so a game
whose scores are equal after an even handicap is a draw. The draw comes from a stream of its own,
seeded with a mix of the corpus seed and the game, so the game's other random numbers, its start
plies and temperature draws, are those it has at one handicap. Each record names its game's
handicap, assembly checks it against the game's draw, and positions merge only with copies played
to the same handicap, so a corpus can hold one position once for each handicap. The net reads the
handicap through the side to move's margin, its value's input, so a corpus of several handicaps
shows it how the value moves with the margin. The settings name the range only when it is not 11
through 11, so a corpus made before it existed keeps its settings.

A range of 8 through 20 half-points, 4 to 10 points, covers 3 points either side of the game's 7
([research log](research-log.md), 2026-12-14).

With `--handicap-core-percent p` (0, the default, draws uniformly from the whole range), a share of
p percent of games draws its handicap uniformly from a core, `--handicap-core-min-half-points`
through `--handicap-core-max-half-points`, within the range, and the others uniformly from the
range's handicaps outside the core. `mcts6` draws 80% of games from 12 through 16, 6 to 8 points,
and 2.5% from each of 8 through 11 and 17 through 20. The draw comes from the handicap's own
stream, and the settings name the core only when p is above 0.

A chunk records its build (commit and whether the tree had changes) and the settings, and
assembly refuses chunks from more than one build or with other settings, chunks that do not
cover each game once, and games whose moves, positions, or results do not agree.

## Playout caps

KataGo's playout cap randomization (Wu, 2019, "Accelerating Self-Play Learning in Go") spends
full searches on the positions a net learns its policy from and plays the rest of a game quickly.
With `--fast-simulations f` (0, the default, makes every move a full search), each move after the
start plies is a full search of `--simulations` with a chance drawn from the game's random
numbers, and otherwise a fast search of f simulations. The chance is
`--full-search-percent-close` (50 by default) when the position is close, the root value of the
search before the move (the mean chance of a win over its root's visits) lying from
`--decided-root-value` (0.15) through 1 less it (0.85), and `--full-search-percent-decided` (10)
when it is decided; the first move after the start plies counts as close. Only full searches are recorded, each with the
game's result, so a game records some of its moves in order of ply, and the record format is
unchanged. Before `--temperature-plies` a full search's move is drawn in proportion to its visits
and a fast search's in proportion to visits^(1 / `--fast-temperature`) (1 by default; `mcts6` uses
0.5, which plays the most visited moves more often); after it, both play the most visited, or draw
at the [late temperature](#temperature).

Assembly groups a capped corpus's records by game: each game's are in order of ply from its start
ply, each holding the stones of the one before and its move, with one handicap and a result its
margin's parity can give; a game recorded to its last move must have the result its moves give.
A game may record nothing. The settings name the cap only when f is above 0.

## Root exploration

Full searches can explore their root as AlphaZero and KataGo do, so that a policy learns about
moves its net does not yet like. Each is off by default, it needs PUCT on one thread, and the
settings name it only when it is on:

- `--root-noise-weight w` mixes Dirichlet noise into the root's priors, `(1 - w) * prior + w *
  noise` (Silver et al., 2017), with concentration `--root-noise-alpha` (10.83) over the number of
  legal moves, held within 0.15 and 2. The noise is drawn from the game's random numbers, as
  Gamma deviates in square order (Marsaglia and Tsang, 2000).
- `--forced-playouts k` selects a root move with prior p (after noise) and fewer than
  floor(sqrt(k * p * N)) visits before any other, N being the root's visits so far (Wu, 2019).
  The recorded visits are then pruned: each move other than the most visited whose mean is below
  the most visited's keeps only the visits PUCT would have given it with the net's priors before
  its value fell below the best move's, rounded up, and a move left with one visit or none keeps
  none. A full search's move before `--temperature-plies` is drawn from the pruned visits, unless
  `--move-visits raw` ([Temperature](#temperature)).
- `--root-first-play-reduction r` gives the root's unvisited moves a first-play reduction of r in
  place of the search's, so that a search with `--first-play-reduction 0.2` can try every root
  move at once at r = 0 (KataGo's split first-play urgency).

An explored search starts a new graph and keeps the net's priors in it: the noise is an overlay of
the root's selection, never written to a node or an edge, so the graph a later search reads holds
what the net gave. A fast search never explores.

## Temperature

Without the two settings below, every move after `--temperature-plies` is the most visited of a
search that gives a position the same result in every game, so two games that meet stay together
to the end. They are off by default, and the settings name each only when it is on.

- `--move-visits raw` draws a full search's moves from all of its visits, forced and noisy ones
  included, instead of the pruned ones its record keeps (`target`, the default). Without forced
  playouts the two are the same.
- `--late-temperature t` draws moves from `--temperature-plies` on in proportion to
  visits^(1 / t) instead of playing the most visited. With `--late-temperature-halflife h` (0, the
  default, holds it at t), the temperature starts at 1 and halves its distance to t every h plies:
  t + (1 - t) * 2^(-(ply + 1 - temperature plies) / h). At t = 0.25 a move with 9 times another's
  visits is drawn 6,561 times as often, and one with 1.2 times about twice as often. With
  `--late-temperature-positions close` (`all` is the default), the late temperature applies only
  while the search's root value is within `[decided_root_value, 1 - decided_root_value]`, and
  decided positions play the most visited move so winning games do not drop outcomes to random
  moves.

`mcts6` had neither, and only 26% of its recorded positions were distinct. With both (raw visits,
a late temperature of 0.25 with a half-life of 3 plies) and the start mix above, 87% of the
positions of its first 20,000 games were distinct, as many as `mcts5`'s ([research
log](research-log.md), 2026-12-17).

## Merging and splits

Assembly turns each position into its canonical orientation (the least key under the board's 8
turns and mirrors, as minimax's data does), turns its visits with it, and merges every copy of a
position played to one handicap into one record: the count of copies and the sums of their results, final margins,
root values, and visits. The empty board is in every game, so its record has a count of the
number of games.

Each canonical position goes to one split by a hash of its stones alone, so a position is in the
same split in every corpus: 10% test, 10% validation, the rest train. Positions of one game land
in different splits, which makes validation a little optimistic about the value.

## Records

Every number is little-endian. A chunk's `chunk.bin` is a text header, ending with an empty line,
followed by game records; a corpus's `records.bin` holds position records ordered by player one's
stones, then player two's, then the handicap; a features artifact's `features.bin` holds feature records in the
corpus's order.

Game record, 236 bytes, one per recorded move of a game:

| Offset | Field | Type |
|---|---|---|
| 0 | player one's stones | u64 bitboard |
| 8 | player two's stones | u64 bitboard |
| 16 | game | u64 |
| 24 | ply (stones on the board) | u8 |
| 25 | move played (square index) | u8 |
| 26 | result for the side to move: 2 win, 1 draw, 0 loss | u8 |
| 27 | the game's handicap less 11, in half-points (0 for 5.5 points) | i8 |
| 28 | final margin for the side to move, half-points after the handicap | i32 |
| 32 | root value: the mean chance of a win over the root's visits | f64 |
| 40 | visits of each square at the root, by square index | 49 × u32 |

Position record, 236 bytes:

| Offset | Field | Type |
|---|---|---|
| 0 | player one's stones, canonical orientation | u64 bitboard |
| 8 | player two's stones | u64 bitboard |
| 16 | count of copies | u32 |
| 20 | sum of results (half-points) | u32 |
| 24 | sum of final margins | i32 |
| 28 | ply | u8 |
| 29 | split: 0 train, 1 validation, 2 test | u8 |
| 30 | the handicap less 11, in half-points (0 for 5.5 points) | i8 |
| 31 | reserved, 0 | u8 |
| 32 | sum of root values | f64 |
| 40 | sum of visits of each square, canonical orientation | 49 × u32 |

Feature record, 436 bytes: the position record, then the points the side to move would gain on
each square (49 × i16), the opponent's (49 × i16), and the side to move's margin in half-points
after the handicap (i32), the inputs of [`mcts-v0`](mcts.md#mcts-v0). A square with a stone has
gain -32768.

## Manifests

A corpus's `manifest.json` names the corpus, the build that played its games and the one that
assembled them, the settings (as strings, with the teacher net's SHA-256 when there is one), the
counts of games, game records, positions, and each split, and the SHA-256 of `records.bin`. A
features `manifest.json` names its build, the corpus's ID and manifest SHA-256, the counts, and
the SHA-256 of `features.bin`. Each artifact's `COMPLETE` marker names the SHA-256 of its manifest
(of `chunk.bin` for a chunk), and an artifact that is still being written has `INCOMPLETE`
instead.
