# MCTS Engine

`poe2_mcts` is a second engine for the 7x7 game, a Monte Carlo tree search. It is an experiment:
the aim is to see how the algorithm does in this game and to improve it in measured steps, not
to make it beat minimax. It is UCT, and it judges a position either by a game of uniformly
random moves (the first version, and the default) or by minimax's `pattern-gain` net. It uses the
game's rules (`game/`), the engine protocol (`poe2_engine_stdio`), and minimax's evaluator and
nets, which it reads and does not change. The browser package does not include it.

```bash
cmake --build --preset release --target poe2_mcts
build/release/engines/mcts/poe2_mcts [--objective win|margin] [--value playout|net] \
  [--net <file>] [--exploration <c>] [--seed <n>] [--tree-mb <size>]
build/release/engines/mcts/poe2_mcts --version [options]
```

## Search

Each simulation takes four steps from the position being searched:

1. **Select.** While a node has tried every move, go to the child with the highest
   `mean + c * sqrt(ln(parent visits) / child visits)` (UCB1; Auer, Cesa-Bianchi, and Fischer,
   2002, applied to trees as UCT by Kocsis and Szepesvari, 2006). `c` is 0.5 by default, which
   beat UCT's √2 in a gate with random playouts ([research log](research-log.md), 2026-12-09).
2. **Expand.** At the first node with an untried move, add one: a random untried move.
3. **Judge.** Find a final margin and a chance of winning for the position reached, by the
   value (`--value`):
   - `playout`, the default: play uniformly random moves until the board is full and score the
     game. The chance of winning is 1, 0, or a half for a draw.
   - `net`: the net's score, the same one minimax's leaves use, as the margin. The chance of
     winning is read from the score by the curve below. With 2 empty squares or fewer the score
     is the result of perfect play, so the chance is 1 or 0.
4. **Back up.** Add the result to every node on the way down.

Every node keeps both results of its simulations, whatever the objective: the sum of the chances
of winning and the sum of the final margins, in half-points after Player 2's handicap, each for
the player who made the move into the node. The objective chooses which of the two selection
uses:

- `win`, the default: the mean is the node's mean chance of winning.
- `margin`: the mean is the node's mean margin divided by the range of final margins the
  search's simulations have had so far (highest less lowest), so that the means a node compares
  span at most 1, as chances do.

### Win chance

The net's score estimates the final margin. The chance that the side to move wins is a logistic
curve of it, `1 / (1 + exp(-(score * a(e) - m(e) - p(e))))` with the score in half-points and `e`
empty squares: the steepness `a` is quadratic in `e`, and two offsets are straight lines in it,
`m` for the side to move and `p` for Player 1 (added when Player 1 is to move, subtracted when
Player 2 is). It was fitted to the outcomes of 1,600 games that minimax with `run2/g000` played at
100,000 positions a move from `development-v2` openings, 60,818 positions with 3 or more empty
squares, and checked on 400 more (`tools/mcts_win_chance.py`; `docs/research-log.md`,
2026-12-09). The curve is steepest late in the game: one half-point is
worth more with few squares left. The net rates the side to move too high early in the game and
Player 1 too high later, which the offsets take out. The curve belongs to that net; with
another net it is only an approximation.

When the search stops, the engine plays the root move with the most visits, the lower square
index among equal visits. Its reported score is that move's mean margin, rounded to
half-points, for the side to move. The principal variation follows the most visited child from
the root down.

The search starts from an empty tree for every move. It does not merge turned or mirrored
positions, and it runs on one thread.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--objective win\|margin` | `win` | what selection maximizes |
| `--value playout\|net` | `playout` | how a simulation judges the position it reaches |
| `--net <file>` | built in | the net of the `net` value, a net file as minimax takes it ([nets](nets.md)) |
| `--exploration <c>` | 0.5 | the constant `c` above, any number from 0; 0 always takes the best mean |
| `--seed <n>` | 1 | the seed of the random numbers, 0 through 2^64 − 1 |
| `--tree-mb <size>` | 256 | the most memory the tree may take, 1 through 65536 MiB |

## Limits

`go nodes <n>` stops after n simulations and `go movetime <ms>` after that many milliseconds; with
both, the search stops at whichever comes first. A search has no depth, so `go depth` is
ignored. A `go` with neither limit reports `info error mcts_requires_nodes_or_movetime` and
answers the first legal move.

Each search draws its random numbers from the seed and the position's hash. So a position
searched for the same number of simulations gives the same result every time, whatever the engine
searched before; the debug and release builds give the same result too. The random numbers are
SplitMix64 and Lemire's bounded integers, written out rather than taken from the standard
library, whose distributions differ between compilers. The engine's code is compiled without
fused multiply-adds (`-ffp-contract=off`), which round `a * b + c` once instead of twice and
which only a build for a processor that has them would use: selection compares means that can
agree to the last digits, so one rounding difference changes the rest of a search. With the net
value it did in 11 of 150 searches between the release and debug builds, from the empty board
and after `d4 c3` ([research log](research-log.md), 2026-12-09).

## Memory

A node takes 48 bytes, so the default 256 MiB holds 5,592,405 nodes. A simulation adds one node
until the tree is full. Then the tree stops growing, and each later simulation ends at the node
where it would have added one. On the development machine one second adds about 700,000
nodes, so the default tree fills after about 7 seconds.

## Output

After each search the engine reports two lines before `bestmove`. From the empty board with
`go nodes 100000` and the default options:

```text
info objective win value playout winrate 0.6189 meanmargin 17.95 simulations 100000 treenodes 100001 treecapacity 5592405 lowestmargin -303 highestmargin 329
info score 18 nodes 100000 pv d4 e3 b5 e4 a1
bestmove d4
```

With `--value net`:

```text
info objective win value net winrate 0.7183 meanmargin 6.47 simulations 100000 treenodes 100001 treecapacity 5592405 lowestmargin -43.34375 highestmargin 43.8125
info score 6 nodes 100000 pv d4 d3 e4 c4 c3 e5 d5 f3 b5 f4 d6 f5 f2 e3 d2 f6 g5
bestmove d4
```

`winrate` and `meanmargin` are the best move's, for the side to move. `nodes` is simulations.
`lowestmargin` and `highestmargin` are the extremes of the simulations' final margins, for
Player 1. The handshake and `--version` report `version`, `objective`, `value`, `net` (with the
net value: its name, ID, and SHA-256, as minimax reports it), `exploration`, `seed`, and
`tree-bytes`.

## Speed

On the development machine the release build runs 0.61 to 0.83 million simulations a second on
one thread with playouts. With the net it runs 0.23 to 0.34 million from the empty board,
depending on the seed, 0.30 million after `d4 c3`, and 0.88 million after 16 moves (searches of
one second; 2026-12-09). A playout from the empty board is 49 moves; the net judges a position
with one evaluation, as at a minimax leaf, so its speed depends on how deep the tree grows. With
`c` at 0.5 the tree of an early position grows deep (principal variations of 26 to 34 moves
after one second), and each simulation compares the moves of every node on its way down; with
`c` at √2 the net runs 0.72 to 0.92 million in the same searches.

## Matches

The runner plays it like any engine. Eval names it by its path under the build's `engines/`
folder, `mcts/poe2_mcts`:

```bash
build/release/runner/poe2_runner match \
  --p1 build/release/engines/mcts/poe2_mcts \
  --p2 build/release/engines/minimax/poe2_minimax \
  --timeout-ms 1000 --go-movetime-ms 100
```

How it fares against random, greedy, and minimax opponents: `docs/research-log.md`,
2026-12-09. A change to it is gated against the MCTS before it and recorded in
`eval/results.csv` with kind `mcts-gate` ([evaluation.md](evaluation.md#mcts-gates)).

## Not yet

Each of these is a possible next step, to be measured before it is kept: keeping the tree from
one move to the next, merging turned and mirrored positions, playouts that prefer good moves,
mixing a playout with the net's score, a short playout before the net, a policy and value net of
its own, threads, and the browser package. Before the browser package uses it, check that a
search with a simulation limit gives the native result there: selection calls `std::log` and the
win chance `std::exp`, whose last bit can differ between C libraries.
