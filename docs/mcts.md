# MCTS Engine

`poe2_mcts` is a second engine for the 7x7 game, a Monte Carlo tree search. It is an experiment:
the aim is to see how the algorithm does in this game and to improve it in measured steps, not
to make it beat minimax. This first version is the textbook form, UCT with uniformly random
playouts. It uses the game's rules (`game/`) and the engine protocol (`poe2_engine_stdio`), and
nothing of minimax. The browser package does not include it.

```bash
cmake --build --preset release --target poe2_mcts
build/release/engines/mcts/poe2_mcts \
  [--objective win|margin] [--exploration <c>] [--seed <n>] [--tree-mb <size>]
build/release/engines/mcts/poe2_mcts --version [options]
```

## Search

Each playout takes four steps from the position being searched:

1. **Select.** While a node has tried every move, go to the child with the highest
   `mean + c * sqrt(ln(parent visits) / child visits)` (UCB1; Auer, Cesa-Bianchi, and Fischer,
   2002, applied to trees as UCT by Kocsis and Szepesvari, 2006).
2. **Expand.** At the first node with an untried move, add one: a random untried move.
3. **Play out.** Play uniformly random moves until the board is full, and score the game.
4. **Back up.** Add the result to every node on the way down.

Every node keeps both results of its playouts, whatever the objective: wins (a draw counts
half) and the sum of the final margins, in half-points after Player 2's handicap, each for the
player who made the move into the node. The objective chooses which of the two selection uses:

- `win`, the default: the mean is the node's win rate.
- `margin`: the mean is the node's mean margin divided by the range of final margins the
  search's playouts have had so far (highest less lowest), so that the means a node compares
  span at most 1, as win rates do.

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
| `--exploration <c>` | √2 | the constant `c` above, any number from 0; 0 always takes the best mean |
| `--seed <n>` | 1 | the seed of the random numbers, 0 through 2^64 − 1 |
| `--tree-mb <size>` | 256 | the most memory the tree may take, 1 through 65536 MiB |

## Limits

`go nodes <n>` stops after n playouts and `go movetime <ms>` after that many milliseconds; with
both, the search stops at whichever comes first. A search has no depth, so `go depth` is
ignored. A `go` with neither limit reports `info error mcts_requires_nodes_or_movetime` and
answers the first legal move.

Each search draws its random numbers from the seed and the position's hash. So a position
searched for the same number of playouts gives the same result every time, whatever the engine
searched before; the debug and release builds give the same result too. The random numbers are
SplitMix64 and Lemire's bounded integers, written out rather than taken from the standard
library, whose distributions differ between compilers.

## Memory

A node takes 48 bytes, so the default 256 MiB holds 5,592,405 nodes. A playout adds one node
until the tree is full. Then the tree stops growing, and each later playout starts from the
node where it would have added one. On the development machine one second adds about 700,000
nodes, so the default tree fills after about 7 seconds.

## Output

After each search the engine reports two lines before `bestmove`. From the empty board with
`go nodes 100000` and the default options:

```text
info objective win winrate 0.6342 meanmargin 20.45 playouts 100000 treenodes 100001 treecapacity 5592405 lowestmargin -283 highestmargin 311
info score 20 nodes 100000 pv d4 c4 b2 a1
bestmove d4
```

`winrate` and `meanmargin` are the best move's, for the side to move. `nodes` is playouts.
`lowestmargin` and `highestmargin` are the extremes of the playouts' final margins, for Player 1.
The handshake and `--version` report `version`, `objective`, `exploration`, `seed`, and
`tree-bytes`.

## Speed

On the development machine the release build runs 0.68 to 0.81 million playouts a second on one
thread (searches of one second from the empty board, after `d4 c3`, and after 16 moves;
2026-12-09). A playout from the empty board is 49 moves.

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
2026-12-09.

## Not yet

Each of these is a possible next step, to be measured before it is kept: keeping the tree from
one move to the next, merging turned and mirrored positions, playouts that prefer good moves,
the `pattern-gain` net as the value of a new node instead of a playout, a policy and value net
of its own, threads, and the browser package. Before the browser package uses it, check that a
search with a playout limit gives the native result there: selection calls `std::log`, whose
last bit can differ between C libraries.
