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
the root's visits; from then on it is the most visited. Game `g` draws its moves from SplitMix64
seeded with a mix of the corpus seed and `g`, and a search's result depends only on its position
and settings ([mcts.md](mcts.md#limits)), so a game is the same whatever thread plays it and
whatever chunk it is in. The data of a corpus is the same byte for byte for any number of workers
and any chunking; the tests hold both.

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
([research log](research-log.md), 2026-12-14). No net has learned from such a corpus yet.

A chunk records its build (commit and whether the tree had changes) and the settings, and
assembly refuses chunks from more than one build or with other settings, chunks that do not
cover each game once, and games whose moves, positions, or results do not agree.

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

Game record, 236 bytes, one per move of a game:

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
