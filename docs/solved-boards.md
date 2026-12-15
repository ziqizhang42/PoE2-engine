# Solved boards

The game is small enough to solve on boards of 3x3, 4x4, and 5x5. `engines/solved` holds what
that takes: the rules for those sizes, an exact search, a builder for a database of every
position, and a compact table of the early positions with the analysis that uses it.

## Values

Points for Player 1 minus points for Player 2 with both sides playing perfectly, before any
handicap:

| Board | Value | After each kind of first move |
| ----- | ----- | ----------------------------- |
| 3x3   | 7     | b2 7, b1 2, a1 -1 |
| 4x4   | 0     | every first move 0 |
| 5x5   | 8     | c3 8, b2 7, c2 7, b1 2, c1 2, a1 -1 |

A first move stands for the moves it turns or mirrors into. With 5.5 points, 7x7's handicap
through 0.17, Player 1 wins 3x3 by 1.5 and 5x5 by 2.5, and Player 2 wins 4x4 by 5.5. So the
browser package gives Player 2 a board's value when a request names no handicap, 7 points on
3x3 and 8 on 5x5, and perfect play draws ([wasm.md](wasm.md#evaluations-and-handicaps)). The
7x7 board is not solved; its handicap of 7 points is the best estimate of its value
([rules](rules.md)).

On a board with an even side, Player 2 can answer every move on the square opposite it
through the centre, which ends with equal scores, so the value is at most 0. On a board with
an odd side, Player 1 can take the centre and then answer the same way, so the value is at
least 1.

## What is stored

Every stored value is for one position and means the same thing everywhere: the most the side
to move can still add to its lead under perfect play, that is, its gains from here to the end
of the game minus the opponent's. The final margin for the side to move is its lead now plus
that value. Player 1 always moved first, so the stones on the board say whose turn it is, and
the value does not depend on the order the stones were played in.

A position is worth the best of `gain(move) - value(position after the move)` over its moves,
where `gain` is what the move adds to the mover's score. The database is built from that rule
and the table is checked against it.

## The search

`Solver<N>` is an alpha-beta search to the end of the game with no evaluation: its answers
are exact. It remembers positions in a hash table that treats turned and mirrored boards as
one position, tries the remembered move first and then the moves that gain the most, and
answers the last two empty squares without searching. `margin_from(position, floor)` finds a
margin already known to be at least `floor` by testing upward from it, which costs one narrow
search when the margin sits on the floor.

When the memory is full, a new position takes the place of the one in its bucket that is
nearest the end of the game, which costs the least to search again, and is dropped when it is
nearer the end than all of them. That holds among the positions of one analysis only.
`start_unrelated_search()`, which an analysis calls first, makes everything remembered until
then give way before anything newer, while it stays usable until it is replaced. Without it
the positions of earlier analyses fill the memory and every analysis is slower than the last:
0.4 s at first and 3 to 5 s after a hundred 5x5 positions with 8 stones.

The search alone solves 3x3 and 4x4 at once. On 5x5 it is fast from about nine stones on and
too slow before that, which is what the table is for.

The line patterns the scoring needs are gathered with BMI2 instructions where the build has
them and by a multiplication where it does not (the debug build and the browser package). The
tests run both and compare them.

## The database

```bash
build/release/engines/solved/poe2_solved_table database 5 <directory> --memory-gb 22
```

writes one file per ply, `ply_KK.i8`, holding one signed byte per position with K stones. The
byte of a position is at

```text
colex_rank(occupied squares) * C(K, ceil(K / 2)) + colex_rank(Player 1's stones among them)
```

where a square is `row * N + column` with a1 as 0, and the colex rank of a set of bits is its
place among all sets of that size in increasing numeric order. Turned and mirrored copies of
a position are all stored, so a position's byte is found without searching.

The plies are computed backwards from the full board, each from the one after it. The ply
after it is too large to hold at once near the middle of the game, so each ply is computed in
two passes, split by whether the position's occupied set holds the last square, and each pass
holds only the part of the next ply it reads.

On 5x5 that is 161,995,031,226 positions: 162 GB of files (151 GiB), the two largest plies
26.3 GB each. The largest pass holds 17.9 GB, and the build refuses to start a ply that needs
more than `--memory-gb`. It took 49 minutes on this machine's 12 threads with other jobs
running beside it. Pages are dropped
from the page cache as they are read and written, so the files do not count against a memory
limit; run it under one anyway (`AGENTS.md`).

A build that is interrupted keeps its complete plies and continues from the first missing one
when the same command is run again. A ply is written under a `.partial` name and renamed when
it is complete.

## The table

The browser package cannot carry 162 GB. A table keeps only the positions with at most K
stones, and of those only one of each set of turned and mirrored copies: for every ply, the
occupied sets that are the smallest of their eight images, in increasing order, and for each
of them one value per way of giving Player 1 its share of the stones.

A lookup turns the position to the smallest image of its occupied set, finds that set by
binary search, and adds the colex rank of Player 1's stones among the occupied squares.

The 5x5 table through 8 stones has 12,176,873 positions. Positions with more stones are
searched: `Analyzer<N>` gives one line per group of equivalent moves with its exact margin,
taking each move's value from the table when the table reaches the position after it and from
the search otherwise. A search just past the table starts from the bound the table gives.

With that table the slowest positions are the ones with 8 stones, where every move is
searched. One analyzer with 32 MiB of search memory, random positions, on this machine
(release build; the browser figures are the package in a Worker, the same in Chromium 151 and
WebKit 26.5 within a few percent):

| | Native | Browser |
| --- | --- | --- |
| Unpacking the table | 0.9 s | 1.2 s, with the rest of `createEngine` |
| Up to 7 stones: every value | at once | at once |
| Up to 7 stones: the best line to the end | 0.04 s, 0.6 s at worst | 0.06 s, 0.3 s at worst |
| 8 stones: every value | 0.33 s, 0.9 s at worst | 0.45 s, 1.0 s at worst |
| 9 stones: every value | 0.20 s, 0.8 s at worst | 0.26 s, 0.65 s at worst |
| 10 stones: every value | 0.07 s, 0.2 s at worst | 0.09 s, 0.24 s at worst |

Each figure is the median and the slowest of 60 to 100 positions. More search memory than
16 MiB gains nothing at 8 stones; 8 MiB makes the slowest position half again as slow and
4 MiB nearly three times.

## The table file

```bash
poe2_solved_table cut 5 <database directory> 8 <table file>
poe2_solved_table check 5 <table file> [--below-ply <n>]
```

`cut` reads the plies from a database, confirms that every position below the last ply is
worth what its best move leads to, packs the table, unpacks it again to compare, and writes
the file. `check` unpacks a file and repeats the comparison with the best moves, for the
positions with fewer than `--below-ply` stones if it is given.

A table file is a 32-byte header and one range-coded payload. Integers are little-endian.

| Offset | Bytes | Content |
| ------ | ----- | ------- |
| 0  | 8 | `POE2TBL1` |
| 8  | 1 | board size |
| 9  | 1 | last ply (most stones covered) |
| 10 | 1 | value of the empty board, signed |
| 11 | 5 | zero |
| 16 | 8 | number of positions |
| 24 | 8 | FNV-1a 64 of every value, ply by ply in table order |

The payload holds plies 1 to the last, in table order. The reader always knows the plies
below the one it is reading, and a position's value is bounded by them: taking away one of
the last mover's stones `s` leaves a position (a parent) whose value is at least
`gain(s) - value(here)`, so

```text
value(here) >= gain(s) - value(parent without s)      for every stone s of the last mover
```

The file stores how far each value lies above the largest of those bounds. The distance is
written as a row of yes-or-no answers ("is it further?") through a binary range coder (the
LZMA one: 32-bit range, 12-bit probabilities). Each answer has its own adaptive probability,
chosen by the step (twelve slots, the last shared by every later step) and by a context of
things the reader already knows:

- the bound, shifted by 24 and limited to 0..63;
- the distance of the value just before in the same occupied set, limited to 7;
- the gap between the bound and the second-largest parent bound, limited to 0..7;
- for the parent that gives the bound, how many of its children read so far sat exactly on
  the bound it gave them (limited to 3) and how many of its children have been read (in
  threes, limited to 5). When several parents give the bound, the one with the fewest such
  children is used, and among those the one with the most children read.

A probability is the average of a fast estimate and a slow one (shifts of 4 and 7) and starts
at one half; the probabilities start over at each ply.

The 5x5 table through 8 stones packs to 2.69 MB, 1.77 bits per position. A reader refuses a
file that is not a table file, is for another board size, covers more than 9 stones, does not
hold the number of positions its header names, decodes to a value outside a byte, does not
end where its last value ends, or fails the checksum.

## The 5x5 table in the repository

`engines/solved/tables/5x5.poe2table` is the 5x5 table through 8 stones: 2,691,342 bytes,
SHA-256 `1f669876dd502e90c85d9c7661051bf94caf05d24b2f19764f07a7cf39b9218e`. The browser
package ships it as `poe2-table-5x5.bin` and analyzes the 5x5 board with it
([wasm.md](wasm.md#board-sizes)). The test `solved_table_5x5` runs `check` on it: in full in
the release build, and below 6 stones in the debug build, which takes 9 seconds to unpack it
and would take 35 for the full comparison.

It came from the commands above. To make it again:

```bash
systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
  build/release/engines/solved/poe2_solved_table database 5 build/solved/db --memory-gb 22
build/release/engines/solved/poe2_solved_table cut 5 build/solved/db 8 5x5-8.poe2table
```

The first command needs 162 GB of disk and most of an hour; the second reads only the
first nine plies (97 MB) and takes a few seconds. The result is the same file byte for byte.

## The 3x3 table in the repository

`engines/solved/tables/3x3.poe2table` is the whole 3x3 game, every position through the full
board: 1,372 positions in 504 bytes, SHA-256
`c31bb4a73738ae26a565e3562b9eb8fcc8628df7895e69d68377603008490703`. It is compiled into the
engine byte for byte, as the built-in net is (`poe2::solved::built_in_3x3_table()`), and the
browser package analyzes the 3x3 board with it, so a site downloads nothing more for that board
([wasm.md](wasm.md#board-sizes)). The table answers every position, so a 3x3 analysis searches
nothing.

It is made by the same commands as the 5x5 table, in milliseconds:

```bash
build/release/engines/solved/poe2_solved_table database 3 build/solved/db3
build/release/engines/solved/poe2_solved_table cut 3 build/solved/db3 9 3x3.poe2table
```

The test `solved_table_3x3` runs both and compares the result with the file byte for byte, and
a unit test compares the compiled-in bytes with a table of every position found by search.
