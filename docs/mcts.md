# MCTS Engine

`poe2_mcts` is a second engine for the 7x7 game, a Monte Carlo tree search. It is an experiment:
the aim is to see how the algorithm does in this game and to improve it in measured steps, not
to make it beat minimax. By default it searches by PUCT, as AlphaZero does ([PUCT](#puct)), with
the net built into it, `mcts12/g000` ([mcts-v5](#mcts-v5)). It can also search by UCT, judging a position
by a game of uniformly random moves (the first version, and the default through 0.16.0), by
minimax's `pattern-gain` net, or by the value of a net of its own. It uses the game's rules
(`game/`), the engine protocol (`poe2_engine_stdio`), minimax's evaluator and nets, which it reads
and does not change, and minimax's net file container. The browser package also defaults to
PUCT when an engine is created with `search: "mcts"`
([wasm.md](wasm.md#mcts)).

```bash
cmake --build --preset release --target poe2_mcts
build/release/engines/mcts/poe2_mcts [--objective win|margin] [--value playout|net] \
  [--net <file>] [--selection ucb1|puct] [--exploration <c>] [--puct <c>] \
  [--first-play-reduction <r>] [--policy-temperature <t>] [--seed <n>] \
  [--tree-mb <size>] [--tree-reuse on|off] \
  [--threads <n>]
build/release/engines/mcts/poe2_mcts --version [options]
build/release/engines/mcts/poe2_mcts_infer --net <file> [--iterations <passes>] < positions.txt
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
   - `playout`: play uniformly random moves until the board is full and score the
     game. The chance of winning is 1, 0, or a half for a draw.
   - `net` with a net of minimax's designs (`--net`): the net's score, the same one minimax's
     leaves use, as the margin. The chance of
     winning is read from the score by the curve below. With 2 empty squares or fewer the score
     is the result of perfect play, so the chance is 1, 0, or a half for a draw.
   - `net` with a net of an MCTS design, the built-in net or one named by `--net`: as PUCT judges ([PUCT](#puct)), a full board
     by its result and any other position by the net's value, its chance of winning. The net
     gives no margin, so this needs `--objective win`, and the engine reports no margins and
     no score.
4. **Back up.** Add the result to every node on the way down.

Every node keeps both results of its simulations, whatever the objective: the sum of the chances of
winning and the sum of the final margins, in half-points after Player 2's handicap, each for the
player who made the move into the node. The handicap is the one the protocol's `position` command
names, from 0 through 1,000 half-points, and the game's 14, 7 points, when it names none
([runner.md](runner.md#engine-stdio-protocol)); `Search::search` takes the browser package's. A
handicap shifts every final margin, so with playouts it changes which games are won and so the
search. An MCTS net reads the handicap too, in the side to move's margin, its value's input, so a
search with one judges both finished games and the net's positions against the handicap it is given,
from -1,000 to 1,000 half-points. A net's value extrapolates at handicaps its games never had.
`mcts4/g000`, the built-in net in 0.19.0, and `mcts3/g000` learned from games whose handicaps
were drawn from 4 to 10 points ([mcts-data.md](mcts-data.md#handicaps)), and read the margin from
the first move: from the empty board, 2,000 simulations with `mcts4/g000` gave Player 1 99.4%
against 0.5 points, 84.2% against 5.5, 61.3% against 7, 12.3% against 10.5, and 0.0% against 20.5
(99.2%, 81.6%, 63.2%, 14.3%, and 0.1% with 0.21.0, without a first-play reduction).
The nets before them learned from games with 11, 5.5 points,
the game's handicap through 0.17: `mcts2/g000`'s value hardly reads the margin before ply 9, so in
the opening its chance barely moves with the handicap (the same searches give Player 1 68 to 70% at
every handicap from 0.5 to 20.5 points), and later it moves about twice as far as its games' results at
other handicaps would ([research log](research-log.md), 2026-12-14). Through 0.12.0 a search with
an MCTS net refused any handicap but 11. The objective chooses which of the two selection uses:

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

When the search stops, UCB1 plays the root move with the most visits, the lower square
index among equal visits. Its reported score is that move's mean margin, rounded to
half-points, for the side to move. The principal variation follows the most visited child from
the root down.

UCB1 searches a tree: a position that two orders of moves reach has a node on each. PUCT merges
them ([PUCT](#puct)). Neither merges turned or mirrored positions.

## PUCT

PUCT, the default (`--selection puct`), searches with a net of MCTS's own ([Nets](#nets)), which
gives a position a value, the side to move's chance of winning, and a prior for each legal move.
It needs such a net, `--value net`, and `--objective win`, as a net of an MCTS design always does;
these are the defaults, and the net is the built-in one unless `--net` names another:

```bash
build/release/engines/mcts/poe2_mcts
build/release/engines/mcts/poe2_mcts --net <file>
```

1. **Select.** While a position has moves, take the move with the highest
   `mean + c * prior * sqrt(position visits) / (1 + move visits)` (PUCT; Silver et al., 2017,
   "Mastering the game of Go without human knowledge"). `c` is 1 by default (`--puct`). A move not
   yet visited counts its position's mean, for the player choosing, less the first-play reduction
   (`--first-play-reduction`, 0.3 for the built-in net). The lower square index wins a tie.
2. **Judge and expand.** A full board scores 1, 0 or a half. For any other position the net
   gives a value. If the graph has room, the search also gets a prior for every legal move.
   It divides the legal policy logits by `--policy-temperature` before the softmax. At
   1.25 this multiplies logit differences by 0.8 and gives lower-ranked moves more prior
   weight. The value, the net file and raw inference stay the same. Self-play always uses
   1 for these priors, independently of the temperatures for sampling moves.
   On one thread it can defer storing some moves until it needs them ([Memory](#memory)).
3. **Back up** through every move on the way down.

For matches and analysis, PUCT plays the visited root move that maximizes
`Q - 1 / sqrt(N)`. `Q` is the child's mean result for the mover, with a draw worth half.
`N` counts visits through this move, including reused visits. A move tried less often
needs a higher mean to win. Ties favor more visits, then the lower square index.
The chosen move comes first in the result, followed by the rest in visit order. The
penalty affects neither the simulations nor the win rates reported. [Training
self-play](mcts-data.md) keeps visit order throughout.

PUCT searches a graph, not a tree: a position has one node however many orders of moves reach it,
found by its stones and side to move in a table, so that what a search finds about a position
counts on every line to it (Czech, Korus, and Kersting, 2021, "Improving AlphaZero Using
Monte-Carlo Graph Search"). A node keeps its visits and the sum of its results, each for the player
who made the move into it. A move, an edge of the graph, keeps its visits, its prior, and its share
of its child's results: its visits times the child's mean when it last looked. A node's sum is its
own judgements plus, for each edge, the edge's visits less its share, so its mean is what its
children's means give it, weighted by the visits through each. When a simulation comes back through
an edge, the edge's share becomes its visits times the child's mean, and the parent's sum gains the
visit less what the share gained. A child that other positions lead to can change through them; a
selection that reads its edge reads the child too and brings the edge and the parent's sum up to
date first, so that no parent keeps a value its child no longer has. An edge whose child has one
parent agrees with it without that read, since only the edge's simulations change the child.
Through 0.20.0 PUCT searched a tree, as UCB1 does. At 100 ms a move against 0.20.0's tree, the
graph won its `mcts-gate` on shuffled `holdout-v3` at 7 points with 58.2% (88-56-50, 194 games,
95% interval 53.6% to 63.9%, normalized Elo +127, `accept_alt`) and scored 57.5% on four threads
each on `development-v3` (200 games, 53.1% to 62.5%), running 0.67 to 0.69 of the tree's
simulations a second on one thread and 0.66 on four ([Speed](#speed); [research
log](research-log.md), 2026-12-16).

Both constants were screened with `mcts4/g000` against 0.21.0's settings, `c` 1 and no reduction, at
100 ms a move on shuffled `development-v3` openings at 7 points, 400 games each ([research
log](research-log.md), 2026-12-16). `c` from 0.5 to 2 played alike (48.0% to 50.2%), and 1.25 tied
1 when both had the reduction. The reduction helped up to about 0.4 (0.2 scored 53.0%, 0.4 54.0%,
0.8 49.5%, and 1 45.8%), but it keeps a search on the moves the net prefers, and with a net whose
priors are worse the search collapses onto them: with `mcts2/g000` on both sides 0.1 scored 53.0%,
0.2 52.0%, 0.3 37.2%, and 0.4 25.5%. The linear policies keep 0.2, which also scored 52.6% on other
openings, 51.2% on four threads each, and 50.5% at 500 ms a move, and won its `mcts-gate` against
0.21.0 on shuffled `holdout-v3` at 7 points with 53.1% (168-141-123, 432 games, 95% confidence
sequence 50.2% to 56.2%, nElo +55, `accept_alt`). Its simulations go deeper (after
`d4 c3`, 500,000 of them average 34 moves where they averaged 24), and the root's mean follows its
best line more closely: after `d4 c3`, 20,000 simulations give Player 1 0.765 against 7 points,
where 0.21.0 gave 0.674. Self-play searches with no reduction unless it is given one.

With a residual policy (`mcts-v4` or `mcts-v5`), play defaults to a first-play reduction of
0.3 and policy temperature of 1.25. The higher reduction makes a move harder to try for the
first time. The softer priors spread the exploration bonus across more moves. Together they
beat 0.2 and 1 with `mcts9/g000` in a same-build gate at 100 ms on shuffled `holdout-v3` at
7 points (51.14% over 658 games, +36.9 normalized Elo, [research log](research-log.md),
2026-12-19). With the linear policies (`mcts-v0` through `mcts-v3`), play keeps 0.2 and 1.
Each option overrides just its own setting, regardless of where `--net` appears.

With a net the search draws no random numbers, so a search with a simulation limit gives the same
result for a position whatever the seed. It keeps no margins: the root moves' mean margins and the
extremes are 0, and the engine reports no score. Its root moves are the moves it visited, each with
its child's mean; after one simulation, which judges the root itself, it plays the move with the
highest prior.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--objective win\|margin` | `win` | what selection maximizes |
| `--value playout\|net` | `net` | how a simulation judges the position it reaches |
| `--net <file>` | built in | the net of the `net` value: one of an MCTS design ([Nets](#nets)), which PUCT requires and UCB1 may use, or a net file as minimax takes it ([nets](nets.md)), which only UCB1 uses; without it, the built-in MCTS net |
| `--selection ucb1\|puct` | `puct` | how a simulation chooses among a node's children |
| `--exploration <c>` | 0.5 | UCB1's constant `c` above, any number from 0; 0 always takes the best mean |
| `--puct <c>` | 1 | PUCT's constant `c`, any number from 0 |
| `--first-play-reduction <r>` | 0.3 for v4/v5, otherwise 0.2 | what PUCT takes from a parent's mean for a child it has yet to visit, 0 through 1 |
| `--policy-temperature <t>` | 1.25 for v4/v5, otherwise 1 | temperature of the policy used by PUCT, any positive finite number |
| `--seed <n>` | 1 | the seed of the random numbers, 0 through 2^64 − 1 |
| `--tree-mb <size>` | 256 | the most memory the tree may take, 1 through 65536 MiB |
| `--tree-reuse on\|off` | `on` | whether a search continues the tree of the search before it ([Tree reuse](#tree-reuse)) |
| `--threads <n>` | 1 | the threads that search each position together, 1 through 256 ([Threads](#threads)) |

Only UCB1 takes `--exploration`. Only PUCT takes `--puct`, `--first-play-reduction` or
`--policy-temperature`. The engine refuses a net of an MCTS design without
`--value net` and `--objective win`. Random playouts need `--selection ucb1`: `--value playout`
alone is refused, not searched by UCB1 in its place. The last `--net` given counts.

So `--selection ucb1 --value playout` is the engine through 0.16.0 in its default settings, and
`--selection ucb1` alone is UCB1 with the built-in net's value. Through 0.16.0 the `net` value
without `--net` read minimax's built-in net; give its file, `engines/minimax/nets/default.poe2net`,
for that. The self-play tool keeps random playouts and UCB1 as its defaults
([mcts-data.md](mcts-data.md)), and its `--value net` reads the built-in MCTS net too.

## Limits

`go nodes <n>` stops once the root has n visits, and `go movetime <ms>` after that many
milliseconds; with both, the search stops at whichever comes first. A new tree's root has a visit
for each simulation, so `go nodes` counts the search's simulations; a reused root's visits from
earlier searches count too ([Tree reuse](#tree-reuse)), as Lc0 counts them. `go depth <n>` stops
the search once the average depth of its simulations, the `depth` it reports, reaches n, as Lc0's
`go depth` does; so with one thread a search to a depth gives the same result every time. A depth
the simulations never reach, such as one beyond the end of the game, leaves the search to its other
limits, and since that can be forever, `go depth` alone is not enough: a `go` with neither `nodes`
nor `movetime` reports `info error mcts_requires_nodes_or_movetime` and answers the first legal
move. Through 0.12.0 `go depth` was ignored.

Each search draws its random numbers from the seed and the position's hash. So a position
searched to the same number of visits from a new tree gives the same result every time, and so
does the same sequence of searches from `newgame`; the debug and release builds give the same
result too. The random numbers are
SplitMix64 and Lemire's bounded integers, written out rather than taken from the standard
library, whose distributions differ between compilers. The engine's code is compiled without
fused multiply-adds (`-ffp-contract=off`), which round `a * b + c` once instead of twice and
which only a build for a processor that has them would use: selection compares means that can
agree to the last digits, so one rounding difference changes the rest of a search. With the net
value it did in 11 of 150 searches between the release and debug builds, from the empty board
and after `d4 c3` ([research log](research-log.md), 2026-12-09).

## Memory

A node takes 48 bytes, so the default 256 MiB holds 5,592,405 nodes. A simulation adds one node
until the tree is full. On the development machine one second adds about 700,000 nodes, so the
default tree fills after about 7 seconds.

A full tree is pruned before the next simulation, so that it keeps growing where the search goes.
The search removes the subtrees below the nodes with fewer visits than a threshold: the smallest
power of two that removes at least half the tree, or, if none does, the one that removes everything
below the root's children. A node whose subtree is removed keeps its own results, and its moves
become untried again, so the search adds its children anew when it comes back to it. The root's
children always stay. A node has at least as many visits as any node below it, so the kept nodes
are the top of the tree, and they keep their order. While it prunes, the search takes 12 more
bytes for every 64 nodes. A search that never fills its tree is not pruned, so it returns what it
did before pruning existed. Until 0.13.0 a full tree stopped growing, and each later simulation
ended at the node where it would have added one, which made long searches barely better than one
that just filled the tree ([research log](research-log.md), 2026-12-12). The diagnostics line
counts the prunings.

PUCT's graph divides its memory between a table and an arena. The table has a word for every 128
bytes, rounded down to a power of two (2,097,152 words, 16 MiB, in 256 MiB), and finds a node by
its position; the arena, the rest, holds nodes of 64 bytes from its bottom and each position's
edges, 32 bytes each and one more for a header, from its top. So that a lookup stays short, a graph
holds at most 65% as many nodes as the table has words (1,363,148 in 256 MiB). Each new position
is charged for its node and a full list of legal moves with a header, about 1.5 KB early in the
game. The default 256 MiB budget lasts about 160,000 simulations with the built-in net.

On one thread, a newly expanded position below the root can start with just its four highest
priors, breaking ties by square. Unvisited moves have the same first-play value, so once all
visited moves have been considered, selection can stop at the best unvisited prior. If the
fourth prior is too small for that shortcut to be safe under rounding, the search stores
all moves. Before taking the fourth move it asks the net for the full list again, keeping
the visits and child links of the moves already tried. A new root and a search on multiple
threads start with full lists. A reused root can inherit a short list.

The shorter lists reduce writes and the amount of data moved between turns. They leave the
pruning budget unchanged. If expanding a list would exceed the space charged so far, the
search packs the live lists together in place, discarding obsolete copies without pruning.
In the C++ graph check, `arena_bytes_used` gives the charge and `arena_bytes_stored` the space
occupied, including obsolete lists. Both exclude the table.

A PUCT graph is pruned before a simulation that starts with room for less than one simulation's (a
node and the empty board's 49 edges with their header), or with the most nodes less one. The
positions with fewer visits than a threshold lose their edges: the smallest power of two that
leaves at most half the arena and half the most nodes, raised until it does. A position that loses
its edges keeps its own results and is a leaf again, and the next simulation that reaches it asks
the net again and adds its moves anew. A position that no remaining edge leads to is removed with
its edges, and so is one a thread wrote but did not link ([Threads](#threads)); the root keeps its
edges. Then the nodes and the edges left move together, keeping their order, and the table is made
again. While it prunes the search takes 12 more bytes for every 64 nodes. A position whose moves do
not fit in a graph that cannot be pruned stays a leaf, and each simulation that reaches it asks the
net again.

On Linux the native engine places the tree in pages of 2 MiB and asks the kernel to back them with
huge pages (`madvise`), which it does unless they are turned off: a search reads nodes all over the
tree, and with pages of 4 KiB many of the reads that missed the caches also missed the processor's
cache of page addresses. Since 0.17.1 searches of 3 s run 2.5 to 5.5% more simulations for it, with
the same results ([research log](research-log.md), 2026-12-14). Other systems and the browser
package allocate the tree as before.

## Tree reuse

A search continues the tree of the search before it when its position is that search's root or
follows it by moves the tree holds, and the handicap is the same. The node of the new position
becomes the root, its subtree is kept, and the rest of the tree is dropped; the kept nodes keep
their order, as after a pruning ([Memory](#memory)). Several orders of the same moves can reach
the position; the search takes the most visited of the nodes they reach. A position the tree does
not hold, such as one before the root or after other moves, starts a new tree. So when the runner
plays a game, each search of the engine continues from the reply it expected, and an analysis that
steps forward through a game keeps what the search found below the move played: about half of the
simulations of the analysis before it ([research log](research-log.md), 2026-12-12).

PUCT finds the new position in its table, whatever the order of the moves to it, removes the
positions it does not lead to, and moves the rest together as a pruning does ([Memory](#memory)).
To find what to keep, it scans nodes in allocation order, starting at the new root. Most children
come after their parents, so the search can fetch the next nodes' moves in advance. When a
transposition first leads to a node the scan has passed, the search follows its moves immediately
until it reaches already marked nodes or nodes still ahead.
The positions below it keep what the earlier searches found about them, through every line, so a
continued search does not return what a new search of its position returns. Through 0.20.0, when
PUCT searched a tree, it did on one thread, apart from `depth` and `seldepth`: the net judges a
position alike wherever a search meets it, so a position's subtree grew as a search of it alone
would ([research log](research-log.md), 2026-12-13). A pruning may have taken the new root's edges;
its visits still count toward `go nodes`, and its moves are added anew.

In the C++ API, `search_explored` can try any root move first. It orders the root moves
before visiting one. If `search` then continues the same root while some visited moves
lie beyond the first unvisited one, it scans the full list so that it considers those moves.

The root's visits from earlier searches count toward `go nodes`, so a search whose reused root
already has as many visits runs no simulation and answers from the tree. `newgame` forgets the
tree, as `--tree-reuse off` does before every search. The runner sends `newgame` before each game,
so a game's searches do not depend on the games before it. A reused tree already has a best move, so
it is reported after the search's first simulation, the first with depths to report. The data tool `poe2_mcts_data`
searches every position from a new tree, so its corpora are the same as before trees were reused.

## Threads

`--threads <n>` has n threads search each position together, the calling thread and n − 1
helpers, sharing one tree without locks, as Leela Zero, KataGo, and Lc0 share theirs and as Fuego
showed can be done without locks (Enzenberger and Müller, 2009). A simulation counts its visit at
each node on its way down, before its result: until its result comes back, the visit counts as a
loss, so the other threads see the move as worse and spread over other moves ("virtual loss";
Chaslot, Winands, and van den Herik, 2008). The results are added with atomic operations on the
way back up. A thread takes one of a node's untried moves with a compare-and-swap, and the new node
takes the next place in the tree with another; it is written before it is linked to its parent,
with release, and a thread that follows the link with acquire sees it whole. When a thread finds
the tree full, the calling thread pauses the helpers between two of their simulations, prunes the
tree ([Memory](#memory)), and lets them go on.

PUCT shares its graph the same way. A simulation counts its visit on each edge and child on its way
down, before its result (virtual loss, as UCB1 does, without separate in-flight bits): until its
result comes back, the visit counts as a loss, lowering both the edge's mean and its share of
exploration. A thread that reaches a new position takes a node's place in the arena and the
position's word in the table with compare-and-swaps; two threads that reach one position at once may
both write a node for it, and the one the table does not take is left without parents for the next
pruning. An edge is linked to its child with a compare-and-swap, and the child counts its parents
with another. A position's edges are added by the first thread to reach it: it marks the node with a
compare-and-swap, asks the net, takes the edges' places with another, writes them, and publishes them
with release. A thread that reaches the node meanwhile judges it by the net, as a position whose
edges did not fit is judged. The edges are written unsorted with the one of highest prior first, and
the first thread to come back once that edge has a visit sorts the others, marking the node as the
adding thread did. Sorting every position's edges when they are added cost the threads a twelfth of
their time, most of it for positions never reached again.

Win sums are stored as fixed-point 64-bit integers scaled by 2^30 (exact for 0, 0.5, and 1, up to
8.5 billion visits), so backing up adds to a node's sum with one atomic addition instead of a
compare-and-swap loop, and a node's conservation invariant is exact. Because visits were already
counted on the way down, backup touches only win sums: one compare-and-swap on each edge (one try on
shared and root edges, retrying only on non-root unshared edges; the root's edges are reconciled at
search end and before pruning) and one atomic addition on its parent. A thread reads a node's sum,
with acquire, before its visits, so every mean it reads lies between 0 and 1, and a selection brings
a shared edge up to date with one compare-and-swap when its child's visits changed since it last
looked. The calling thread prunes the graph, while the helpers wait between two simulations, when a
thread found no room or when the room left might not hold one simulation's. One thread uses no
atomic operations, tracks dirty two-parent edges directly in each edge slice's header bitmask, and
keeps a contiguous visited prefix per node. Through 0.16.0 PUCT searched on one thread.

In WebAssembly the threads read the counts and moves with plain loads, and natively with relaxed
atomic loads. WebAssembly's only atomic load is sequentially consistent, and WebKit before its
change of 2026-10-20 compiled it as a locked addition of zero, a write, so that each read of a
child's counts took its line from the other threads. In WebKit 0.17.0's four threads ran 1.5 times
its one thread, and with 0.17.1's faster simulations atomic loads would have left four threads at
half of one; with plain loads they ran twice one thread, as in Chromium and Firefox ([research
log](research-log.md), 2026-12-14). WebAssembly, unlike C++, defines a plain load that races with a
write. The loads that publish a node's edges, a node's sum read before its visits, and every write
stay atomic.

`go nodes` counts the root's visits on every thread together and stops at exactly that many, but
on more than one thread which simulations make them, and so the result, can change from one run to
the next; one thread, the default, searches as before. The calling thread reports, and looks for a
new most visited move every eight of its own simulations.

## Output

While it searches, the engine reports what it would answer if it stopped: after a simulation that
makes another move the most visited (the first included), and after a simulation when 500 ms have
passed since the start or the last report, checked every 64 simulations. The reports only read
the tree, so they change no search. A new visit leader can leave PUCT's chosen move
unchanged, and the choice can change between reports. After the search it reports two lines
before `bestmove`.
From the empty board with `go nodes 100000` and `--selection ucb1 --value playout`, 56 reports,
of which the first three, then the last two lines:

```text
info depth 1.00 seldepth 1 score -66 wdl 0 0 1000 nodes 1 pv g4
info depth 1.00 seldepth 1 score 48 wdl 1000 0 0 nodes 3 pv a1
info depth 1.02 seldepth 2 score 25 wdl 1000 0 0 nodes 50 pv f3 a3
...
info objective win value playout winrate 0.5971 meanmargin 15.66 simulations 100000 treenodes 100001 treecapacity 5592405 prunings 0 reused 0 lowestmargin -292 highestmargin 358
info depth 3.77 seldepth 5 score 16 wdl 591 13 396 nodes 100000 pv d4 e4 d5 e5 a1
bestmove d4
```

With `--selection ucb1 --net engines/minimax/nets/default.poe2net` (minimax's built-in net,
`run2/g000`), the last two:

```text
info objective win value net winrate 0.5072 meanmargin 0.51 simulations 100000 treenodes 100001 treecapacity 5592405 prunings 0 reused 0 lowestmargin -40.375 highestmargin 48.9375
info depth 9.02 seldepth 15 score 1 wdl 507 0 493 nodes 100000 pv d4 d5 c4 e4 c3 e5 c5 c6 e3 f3 c2 f2 b6 f4 a1
bestmove d4
```

In the reports and the line after the diagnostics, `depth` is the average number of moves from
the root to where the search's simulations left the tree (the node each one added, or the node where it
found no room or no move), with two decimals, rounded down, and `seldepth` the most. Lc0 reports
both, `depth` as the average's whole part, which this engine reported through 0.18.0. `score` is
the best move's mean final margin and `wdl` its wins, draws, and losses in thousandths, both for
the side to move; a draw is a final margin of 0, which needs a whole-point handicap, or with the
net value a position the net scores exactly at 0. `nodes` is the root's visits, which a new tree has one of for each
simulation, and `pv` begins with the chosen move and follows the most visited replies.

In the diagnostics line `winrate` and `meanmargin` are the best move's, for the side to move.
`treenodes` is the size of the tree, `treecapacity` the most it may hold, `prunings` the times
the search pruned it ([Memory](#memory)), and `reused` the root's visits from earlier searches
([Tree reuse](#tree-reuse)); `simulations` are the search's own. `lowestmargin` and `highestmargin` are the extremes of the simulations' final margins, for
Player 1. With a net of an MCTS design the diagnostics line is
`info objective win value net selection <ucb1|puct> winrate <rate> simulations <n> treenodes <n>
treecapacity <n> prunings <n> reused <n>`, and the other lines have no score. With an MCTS net, UCB1
or PUCT, a draw is a finished game with a final margin of 0, which the net value never gives. Through
0.12.0 PUCT counted no draws. With PUCT `treenodes` counts the graph's positions and `treecapacity`
is the most it may hold; their edges take the rest of its memory ([Memory](#memory)).

The handshake and `--version` report `version`, `objective`, `value`, `net` (with the net value:
its name, ID, and SHA-256, as minimax reports it), `selection`, then UCB1's `exploration` or
PUCT's `puct`, `first-play-reduction` and `policy-temperature`, then `seed`, `tree-bytes`,
`tree-reuse`, and `threads`.

## Nets

MCTS's nets are net files in minimax's container ([nets](nets.md#file-format)), with names and IDs
as minimax's have, and designs of their own, which minimax refuses. `poe2_mcts --net` takes a net
of either engine's designs and tells them apart by the design. A net gives a position that is not
over a value logit and a policy logit for each legal move, all integers in units of 2^-10. The
value is the logistic function of its logit, the side to move's chance of winning, and the priors
are the softmax of the legal moves' logits; both are computed in floating point from the integer
logits, so they are the same in every build only as far as `std::exp` is.

`poe2_mcts_infer --net <file>` reads positions as minimax's inference tool does (player-one and
player-two bitboards in hex, one position a line, each with a move to make), each optionally
followed by the handicap its margin is read against, in half-points from 0 to 100 (11 when absent,
as for self-play records, [mcts-data.md](mcts-data.md#handicaps)), and prints each
position's value logit and then the policy logit of each legal move, in square order.
`--iterations <n>` times n passes over the positions instead. `tests/fixtures/mcts-nets/<design>/`
holds a reference net and at least 1,000 positions with their outputs. The tests require every design
the engine runs to reproduce them exactly. The outputs of `mcts-v1`'s and `mcts-v2`'s positions
were computed by the training package from the rules (`poe2_training.mcts_net`), apart from the
engine.

### `mcts-v0`

The skeleton's design: deliberately tiny, so that the training pipeline can be built and tested
end to end before the net matters. Its inputs are what the rules give for the position: each empty
square's gain, the points the side to move or the opponent would score by taking it, and the side
to move's margin, twice its points less the opponent's, with Player 2's handicap, the one the
search plays to (in self-play data, the game's).

- The phase is the ply (stones on the board) divided by 7, rounded down: 0 through 6.
- The squares fall into 10 classes under the board's turns and mirrors, numbered in the order the
  classes first appear by square index (a1 0, b1 1, c1 2, d1 3, b2 4, c2 5, d2 6, c3 7, d3 8,
  d4 9).
- A legal move's policy logit is its class's weight in the phase, plus the phase's own-gain weight
  times the side to move's gain there, plus the phase's opponent-gain weight times the opponent's.
- The value logit is the ply's intercept plus the ply's slope times the margin.

So turning or mirroring a position turns its policy with it and leaves its value. The file has
five tables, with fractional bits 10: class weights (70 × i16, `phase × 10 + class`), own-gain
weights (7 × i16), opponent-gain weights (7 × i16), value intercepts (49 × i32, by ply), and
value slopes (49 × i16, by ply). Intercepts must lie within ±2^24, which keeps every logit inside
32 bits.

### `mcts-v1`

`mcts-v0`'s policy, and a value that also reads what minimax's `pattern-gain` design reads besides
its two-ply closure: the patterns of stones on the board's lines and summaries of the gains. An
offline study on `mcts1/g000`'s games found these the inputs that predict the result early in the
game ([research log](research-log.md), 2026-12-10).

- The value logit is `mcts-v0`'s (the ply's intercept plus the ply's slope times the margin), plus
  a line part and a gain part.
- The line part has one weight for each pattern a scoring line can hold, a pattern and its
  reverse sharing one: 1,716 patterns, the 36 lines of two to seven squares in the four
  directions. A line's pattern is a base-3 number, a digit per square along the line: 0 empty, 1
  the side to move's stone, 2 the opponent's. The patterns of a length are numbered after those of
  shorter lines (lengths 2 through 7 start at 0, 9, 36, 117, 360, and 1,089), and the shared
  weights are numbered by length, then by the smaller of a pattern's number and its reverse's,
  as minimax's `pattern-gain` numbers them. The part sums the weights of the 36 lines' patterns.
- The gain part has a weight for each of 19 summaries of the gains, times the summary: the side
  to move's four largest gains and the opponent's (0 for ranks beyond the legal moves), how many
  moves gain 2, 4, 8, and 16 or more for each, whether a move is best for both, whether the
  opponent's best move is unique, and how much the two-ply closure's choice takes from the
  opponent's best reply (the least such amount when several moves tie for the choice), as
  pattern-gain's gain features (`poe2_training.summaries`).
- Each weight is given at knots of the ply, 0, 28, and 49 for lines and 0, 12, 24, 36, and 49 for
  gains, and interpolated between the two around the ply: each part sums its inputs times the
  two knots' weights, each scaled by the ply's distance to the other knot, and divides the sum by
  the knots' distance once, rounding to the nearest integer with halves away from zero.

The value of a turned or mirrored position is the same. The file has `mcts-v0`'s five tables and
two more, with fractional bits 10: line weights (5,148 × i16, knot-major: `knot × 1716 +
pattern`) and gain weights (95 × i16, knot-major: `knot × 19 + summary`), 5,425 weights in all. A
net reads 2.3 times as long as one of `mcts-v0`: 190 to 200 ns a position against 82 on the
reference nets' 1,000 positions (release build, 2026-12-11).

### `mcts-v2`

`mcts-v1`'s value, and a policy that also reads the pattern of stones on each line through a
square. An offline study of `mcts3/g000`'s games found `mcts-v1`'s policy far short of what its
games could teach and these patterns most of the shortfall that a much larger net could learn
([research log](research-log.md), 2026-12-15).

- A legal move's policy logit is `mcts-v1`'s plus one weight for each scoring line through its
  square, of the line's pattern with the square marked, in the phase.
- A marked pattern is a line's pattern (as `mcts-v1` reads it: a base-3 digit per square, 1 the side
  to move's stone, 2 the opponent's) and one of its empty places, a marked pattern and its reverse
  sharing one: 3,573 in all, 3, 15, 54, 207, 729, and 2,565 for lengths 2 through 7. They are
  numbered by length, then by pattern number, then by place, and a marked pattern takes the
  number of the first of it and its reverse to be reached (`policy_line_classes`).
- A square lies on three or four scoring lines: its row, its column, and each diagonal of two or
  more squares through it; only the corners lie on three.

So turning or mirroring a position turns its policy with it, as in `mcts-v0` and `mcts-v1`. The
file has `mcts-v1`'s seven tables and one more, with fractional bits 10: policy line weights
(25,011 × i16, phase-major: `phase × 3573 + marked pattern`), 30,436 weights in all. A net reads
1.3 times as long as one of `mcts-v1`: 199 ns a position against 152 on the reference nets' 1,000
positions (release build, 2026-12-15).

### `mcts-v3`

`mcts-v2`'s policy, and a nonlinear exact-integer NNUE value head that replaces the linear value of
`mcts-v0` through `mcts-v2`. An offline study of `mcts3` and mixed-start corpora found the linear
value head far behind a 461k-parameter CNN on both in-distribution and mixed-start positions, and
this 35.9k-weight integer NNUE beat that CNN on both while reading in ~309 ns
([research log](research-log.md), 2026-12-16).

- **Policy:** identical to `mcts-v2`'s four tables (`square_class`, `own_gain`, `opponent_gain`,
  `policy_line`; 25,095 weights).
- **Value inputs (50 integers, zero runtime floating point or division):**
  - **Line-pattern accumulator (16 × i16):** each of the 36 scoring lines looks up a 16-element
    embedding by its reversal-symmetric pattern orbit (`1716 × 16`, scale 2^10, each entry within
    `+/-900`) and sums them across all 36 lines into `acc[0..15]`.
  - **Board features (34 × i16):** the 19 integer gain summaries (`poe2_training.summaries`), the 12
    integer ranking features of `pattern-gain-v2` (`poe2::minimax::ranking_features`), and three
    clamped margin bands in half-points after the handicap: `clamp(m, -16, 16)`,
    `clamp(m, -48, 48)`, and `clamp(m, -128, 128)`.
- **Value network (`50 → 64 → 32 → 1` SCReLU + linear margin skip, exact `int16`/`int32`):**
  - Layer 1: `h1_pre[u] = ((acc · w1_line[u] + 64) >> 7) + (board · w1_board[u]) + b1_ply[ply][u]`
    (at scale 2^12; `w1_line` at 2^9 within `+/-4096`, `w1_board` at 2^12, `b1_ply` at 2^12 within
    `+/-2^24`), `c1 = clamp((h1_pre + 8) >> 4, 0, 256)`, `a1 = (c1 * c1 + 128) >> 8`.
  - Layer 2: `h2_pre[u] = (a1 · w2[u]) + b2[u]` (at scale 2^18; `w2` at 2^10, `b2` within
    `+/-2^26`), `c2 = clamp((h2_pre + 512) >> 10, 0, 256)`, `a2 = (c2 * c2 + 128) >> 8`.
  - Output: `logit_mlp = ((a2 · w3) + b3 + 128) >> 8` (at 2^-10; `w3` at 2^10, `b3` within
    `+/-2^26`), plus a non-negative linear margin skip
    `skip = (margin * margin_slope + 16) >> 5` (`margin_slope >= 0`, scale 2^10 per 32 half-points)
    so extreme handicaps beyond `+/-128` half-points remain strictly monotonic.
- Every intermediate sum is proven at compile time to stay within signed 32 bits for any legal
  board, any handicap up to `+/-1000` half-points, and any net accepted by `try_parse_mcts_net`.
  AVX2, SSE4.1, WebAssembly `simd128`, portable C++, and Python compute bit-for-bit identical
  integers.

The file holds 13 tables with fractional bits 10 — the four policy tables followed by `line_emb`
(27,456 × i16), `w1_line` (1,024 × i16), `w1_board` (2,176 × i16), `b1_ply` (3,136 × i32), `w2`
(2,048 × i16), `b2` (32 × i32), `w3` (32 × i16), `b3` (1 × i32), and `margin_slope` (1 × i16) —
61,001 weights in all (~128 KB). On the reference nets' 1,000 positions (release build, 2026-12-16),
an `mcts-v3` net evaluates a position in 309 ns against 204 ns for `mcts-v2` (1.51×).

### `mcts-v4`

`mcts-v3`'s value, and `mcts-v3`'s linear policy plus a residual of one layer of 32 units that
reads the marked patterns of each move and the value net's first hidden layer. An offline probe
found that the two inputs together, with 32 units, bring the policy 0.046 closer to its searches'
visits than the linear policy alone, and 0.145 closer on close positions, where a 461k conv net had
led; each input alone gave a fraction of that ([research log](research-log.md), 2026-12-17).

- A legal move's policy logit is `mcts-v3`'s plus `(sum over units u of a[u] · out[u] + 128) >> 8`
  (`out` at 2^10).
- A unit's pre-activation, at 2^8, is
  `base[phase][square class][u] + ctx[u] + (rows << 3) + own_gain[u] · min(own, 64) +
  opponent_gain[u] · min(opponent, 64)`, where `rows` sums one row of 32 values for each scoring
  line through the square, chosen by the line's marked pattern as `mcts-v2`'s policy chooses its
  weight, but shared by every phase (rows at 2^5, int8), and `own` and `opponent` are the two
  gains of `mcts-v0`'s policy.
- The context `ctx[u] = clamp((a1 · context[u] + 128) >> 8, -8192, 8192)` is computed once a
  position from `a1`, the 64 activations of the value net's first layer (0 to 256), with
  `context` at 2^8. So the policy reads the handicap through `a1`'s margin bands, where
  `mcts-v3`'s policy does not read it.
- The activation is `c = clamp(pre, 0, 255)`, `a = (c · c) >> 8`.
- The bounds the file must keep, rows within ±127, base weights within ±4,096, gain weights
  within ±128, make every pre-activation fit 16 bits: 4,096 + 8,192 + 4 · 127 · 8 + 2 · 128 · 64 =
  32,736. The engine proves it at compile time, with the 32-bit bounds of the context and the
  output sums, for any net that `try_parse_mcts_net` accepts. AVX2, SSE2 (and so SSE4.1),
  WebAssembly `simd128`, portable C++, and Python give the same integers.

The file has `mcts-v3`'s 13 tables and two more, with fractional bits 10: the rows (114,336 × i8,
`marked pattern × 32 + unit`) and the layer (4,384 × i16: `base`, `(phase × 10 + class) × 32 +
unit`; `own_gain`, 32; `opponent_gain`, 32; `context`, `unit × 64 + k`; `out`, 32), 179,721
weights in all (~252 KB). The reference net's fixture has `mcts-v1`'s 1,000 positions and two
more where the gains exceed 64. On `mcts-v3`'s reference positions (release build, 2026-12-17), an
`mcts-v4` net evaluates a position in about 465 ns against 300 for `mcts-v3` (1.55×).

### `mcts-v5`

The value and both terms of the `mcts-v4` policy stay in place. Eight more units per move
can read what the other playable squares on its scoring lines would do. For instance, a
square sharing a row with the move contributes its own diagonal features too. The sum
treats all directions alike and does not distinguish the order of the squares on a line.

Let `a(s)` be the 32 integer policy activations of an empty square. For each unit, take
the dot product of the first 32 weights with `a(s)` to get `local(s)`, and of the last
32 with `a(s)` to get `other(s)`. The policy correction is computed as follows.

1. Sum `other(t)` over all *other* empty squares sharing a row, column or diagonal with
   `s`. The engine accumulates the projections once per line. A corner has a private
   one-square line so all squares can subtract four copies of their own projection.
2. Compute `c = clamp(bias + ((8 * local(s) + sum + 256) >> 9), 0, 255)`. This divides
   the neighbor sum by eight and rescales both terms together, rounding once.
3. Add `(sum over units of ((c * c) >> 8) * out + 128) >> 8` to the move's logit.
   A zero readout gives exactly the original policy.

The sixteenth table holds 528 signed 16-bit integers. The matrix comes first, in
eight rows of 64 at scale 2^6, each weight restricted to the signed byte range.
Eight biases at scale 2^8 and eight output weights at 2^10 follow. The net has
180,249 parameters. The integer reference computes the sum directly by square
and the native AVX-512 VNNI path projects both halves together.

### Self-play data

`poe2_mcts_data` plays the games MCTS's nets learn from and turns them into training records:
[mcts-data.md](mcts-data.md).

### Training runs

`poe2-train` trains MCTS's nets from recipes of their own, generation by generation, each gated
against the one before: [mcts-training.md](mcts-training.md).

## Speed

With `mcts4/g000`, the built-in net at the time, PUCT ran 0.59 million simulations a second on one thread after
`d4 c3` and 0.73 million after 10 stones (`a1 g7 d4 b6 f2 c3 e5 d2 d6 b4`) in the default 256 MiB
graph (0.63 and 0.80 million in 64 MiB), and UCB1 with random playouts 1.67 and 1.86 million (the
release build on the development machine, searches of one second against 7 points on a new engine,
medians of 5, 2026-12-16). Two, four, and eight threads with the built-in net run 0.76, 1.11, and
1.23 million after `d4 c3` and 0.90, 1.36, and 1.60 million after 10 stones, 1.3, 1.9, and 2.1 times
one thread and 1.2, 1.9, and 2.2 times. Those figures are without a first-play reduction, as through
0.21.0. With the linear policy's 0.2 one thread runs 0.94 times as many after `d4 c3` and 1.02 times after 10
stones (0.554 and 0.746 million against 0.590 and 0.730), and four threads 0.98 and 1.00 times
(medians of 7 alternating one-second searches, 2026-12-16): the same code, but the simulations go
deeper, so each takes more selections, and more of them end on a position the graph already holds
instead of asking the net.

Through 0.20.0, when PUCT searched a tree, it ran 0.85 and 1.09 million on one thread in the same
runs, 1.11 and 1.15 million with `mcts2/g000` (an `mcts-v2` net reads a position in 1.3 times as
long, [`mcts-v2`](#mcts-v2)), and 1.12, 1.69, and 2.13 million and 1.42, 2.05, and 2.34 million on
two, four, and eight threads. A simulation of the graph does more: on its way down it reads each
position's node and then its edges, which lie apart, where a tree's node held its children's
counts; it syncs shared edges whose children changed; and on its way back it updates both the edge
and the parent. Storing fixed-point win sums (one atomic addition instead of a compare-and-swap
loop), counting visits once on the way down, carrying child win sums across single-try edge updates,
and skipping unchanged shared edges recovered 18–26% on one thread and 27–90% on four and eight
threads, matching 0.20.0's thread-scaling curve. 0.17.0 ran 0.52, 0.54, 1.01, and 1.00 million with
`mcts2/g000` and random playouts, with the same results at a fixed number of simulations ([research
log](research-log.md), 2026-12-14, 2026-12-15, and 2026-12-16).

Earlier, on 2026-12-09, the release build ran 0.61 to 0.83 million simulations a second on one
thread with playouts. With minimax's net as its value it ran 0.23 to 0.34 million from the empty
board, depending on the seed, 0.30 million after `d4 c3`, and 0.88 million after 16 moves
(searches of one second). A playout from the empty board is 49 moves; the net judges a position
with one evaluation, as at a minimax leaf, so its speed depends on how deep the tree grows. With
`c` at 0.5 the tree of an early position grows deep (principal variations of 26 to 34 moves after
one second), and each simulation compares the moves of every node on its way down; with `c` at √2
the net runs 0.72 to 0.92 million in the same searches.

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
mixing a playout with the net's score, a short playout before the net, threads, and nets in the
browser package. There a search with random playouts and a simulation limit gives the native
result (20,000 simulations after `d4 a1 c4` in Node, Chromium, Firefox, and WebKit), though
selection calls `std::log`, whose last bit can differ between C libraries. The net value's win
chance calls `std::exp` too; check it there before the package offers a net.
