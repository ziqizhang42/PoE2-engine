# Nets

The `pattern-gain` evaluator reads its parameters from a net: a small binary file the engine
loads at start-up. Every engine also has a net built in, used whenever no file is given.

## Using a net

```bash
build/release/engines/minimax/poe2_minimax --net models/<net>.poe2net
build/release/engines/minimax/poe2_minimax_infer --net models/<net>.poe2net < positions.txt
build/release/runner/poe2_minimax_data labels --evaluator pattern-gain --net <net>.poe2net ...
```

`--net` is accepted by the engine, the inference tool, and the data tool's `source`,
`source-chunk`, `source-assemble`, and `labels` commands (the data tool needs
`--evaluator pattern-gain` with it). A file that cannot be used stops the program before it
does anything else, with the reason: not a net file, damaged, a container format or design
this engine does not support, or tables that do not fit the design.

`poe2_minimax --version` prints what the engine is and which net it would use (add `--net`
to check a file). Engine 0.3.0, for example, printed:

```text
version 0.3.0
designs pattern-gain-v1
net run1/g000 633309adb322 a52d5a8118ba116bf07469dba37c08022e7416b19544e823a26265abd7e3e94a
```

The fourth line, currently `node-search 3`, identifies how minimax searches a node
budget. The number changes whenever the same position and net can give a different
result. Engines through 0.4.0 omit this line and mean version 1, which searched every
move at full depth. Versions 0.5.0 through 0.24.0 report `node-search 2`, which added
late move reductions. Node search 3 orders by open lines and both players' gains and
limits replies near the leaves. [Balanced book corrections](evaluation.md#balanced-books)
require the same node search that fitted them.

From 0.9.0 on two more lines follow: `threads <n>`, the threads that search each position
together (`--threads`), and `hash-bytes <bytes>`, the size of the table (`--hash-mb`), as in
[api.md](api.md#minimax-command-line).

The engine sends the same facts during the protocol handshake, as `id version ...`,
`id designs ...`, `id net ...`, `id node-search ...`, `id threads ...`, and `id hash-bytes ...`
lines between `id name minimax` and `poe2ok`.

## The built-in net

The built-in net is the net file `engines/minimax/nets/default.poe2net`. The build embeds it
byte for byte in the engine, the inference tool, the data tool, and the browser package, and
loads it through the same checks as a file given with `--net`, so a built-in net and the same
file loaded with `--net` play identically and record the same SHA-256 in data manifests.
`poe2_minimax --version` names it, and so does each release's heading in `CHANGELOG.md`.

Only `poe2-train handoff --apply` replaces it, with a gate winner already archived under
`models/` ([training-workflow.md](training-workflow.md#candidate-handoff)). The same command
raises the last number of the project version in `CMakeLists.txt` (0.3.0 to 0.3.1), so every
engine version has exactly one built-in net: a release that changes only the built-in net
bumps the patch number, and release notes name the engine version and its built-in net.

The browser package also ships the nets listed in `wasm/nets.csv` as files, strongest first,
each with the gate it won ([wasm.md](wasm.md#nets)). The test "the browser package's nets match
their records" requires exactly one of them to be the built-in net, so `handoff --apply` adds the
net it installs at the top of the list, from its row in `models/index.csv`, and its search to
`wasm/tests/net_searches.txt`, which the test that follows it compares with the adapter's.

## Names and IDs

Every net has one readable name, `<run>/<generation>` (for example `run1/g001`), and one ID:
the first 12 hex digits of the SHA-256 of its file. The full hash is the net's identity
wherever it is recorded. The two nets trained before net files existed, `run1/g000` (v0.2)
and `run1/g001`, keep the IDs earlier records gave them, which are hashes of the C++ headers
they were converted from (`633309adb322` and `8e39040c1537`); their files record that header
hash as `header_sha256`, and their file hashes are recorded beside the IDs.

Training writes nets: candidate validation exports each trained model with
`python -m poe2_training.net_export` (run from `training/minimax`), and every gated model,
winner or not, is archived as `models/candidate-sha256-<digest>.poe2net` beside a record of
its lineage, training, and metrics ([training-workflow.md](training-workflow.md#gate-promotion)).
Teachers, gates, and comparisons load those files; nothing is rebuilt per model.

## Designs

A net states its design, the evaluator it was made for. An engine lists the designs it can
run (`designs` above) and refuses any other. All three minimax designs use the
`pattern-gain` evaluator and accept `--evaluator pattern-gain --net <file>`.

| Design | Evaluator |
|---|---|
| `pattern-gain-v1` | Two-ply closure plus learned line-pattern and gain-summary residuals: per-ply intercepts, three phase knots over 1,716 reversal-orbit line patterns, and five phase knots over 19 gain features, in scale-32 fixed point. |
| `pattern-gain-v2` | `pattern-gain-v1` plus the residual of one layer of 16 units, which read the 19 gain features and 12 ranking features of the squares' gains through weights with five phase knots. Engines from the version after 0.5.0. |
| `pattern-gain-v3` | Extends the same 16 units with 54 counts of open segments, for 85 inputs per unit. |
| `pattern-gain-v4` | Keeps those 85 inputs and adds 16 features that rank squares by immediate gain and open-line potential. |

The MCTS engine has designs of its own in the same container, `mcts-*`, which minimax refuses
([mcts.md](mcts.md#nets)).

Every engine keeps loading every design ever shipped. `tests/fixtures/nets/<design>/` holds a
reference net and 1,000 positions with their evaluations: for `pattern-gain-v1` as the
design's first engine computed them, for v2 through v4 as the training tools' integer arithmetic
computes them. The test suite requires every supported design to have such a
fixture and to reproduce every value exactly.

A net with a layer costs search speed: in the release build on the development machine,
`pattern-gain-v2` searches 0.88 to 0.94 of the positions a second that `pattern-gain-v1` does,
depending on the position ([research-log.md](research-log.md), 2026-12-05). In the browser
package it searches 0.84 to 0.91 of them, depending on the browser; through 0.7.0, whose
engine file had no vector instructions, it searched 0.52 to 0.56
([wasm.md](wasm.md#browser-support)). A net without a layer searches as it did before the
layer existed: the same results at a fixed node count, at the same speed.

### The layer of `pattern-gain-v2`

Every value below is an integer, and every engine computes the same ones. There are three
implementations in `engines/minimax/src/gain_layer.cpp`: 128-bit vector code, written as
SSE4.1, which a build uses where its flags enable SSE4.1, as the browser package's do; 512-bit
vector code, which computes the units' sums in a build whose flags enable AVX-512, as the
native release build's do on the development machine; and portable code, which every other
build uses, as the debug build does. The 512-bit code also has a ranking, which no search
runs, because the 128-bit ranking measured faster on the development machine
([research-log.md](research-log.md), 2026-12-05); it is kept, and tested, for a processor on
which it measures faster. Each vector implementation hands a board with a swing above 255 to
the portable code. The tests compare every implementation a build can run with this
specification; every Clang build for x86-64 compiles the 128-bit code for them, so the debug
build tests it too.

The layer's 31 inputs are taken as the side to move sees them: the 19 gain features, then 12
ranking features. To rank, each empty square has a swing, the sum of both sides' gains
there; squares are ordered by swing and then by the mover's gain, largest first, and an
occupied square counts as nothing. Squares that tie are alike in both gains, so the features
do not depend on how the board is turned. The ranking features are:

- the six largest swings;
- for the first 4, 6, and 8 ranks: the gains taken in turn (the mover takes ranks 1, 3, 5, 7
  and adds its gain there; the opponent takes the others, which subtracts the opponent's
  gain), and the swings with alternating sign, plus on the mover's ranks. The six values are
  stored depth by depth, gains before swings.

At a ply, each bias and each weight is interpolated between the values at the two gain knots
around it, `((right - ply) × lower + (ply - left) × upper) / (right - left)`, rounded to the
nearest integer with halves away from zero. A unit's sum is its bias plus each weight times
its input; sums below zero count as zero. The layer's residual, in the evaluation's scale-32
unit, is the units' sums times their output weights, added up, divided by 2^17, and rounded
the same way. A bias or weight counts 2^-10 and an output weight 2^-12, which is where 2^17
comes from. The residual is added to the evaluation beside the line and gain residuals.

A net is refused unless these stay exact for every possible position: each bias must lie
within ±2^30, which with the inputs' bounds (a gain is at most 255, a count at most 49, a
swing at most 510) keeps every unit's sum inside 32 bits, and the largest total any inputs
could produce must be at most 2^46, a residual of 2^29.

### The segment inputs of `pattern-gain-v3`

The line and gain tables, ranking features, phase knots, activation and rounding all
follow v2. The layer reads 54 additional counts after the original 31 inputs. For the
side to move, cut each of the 36 scoring lines at opposing stones. Count each remaining
maximal segment of length 2 through 7 that contains a friendly stone. Order the counts
by length, then by the number of friendly stones from one through the length. Repeat
for the other side with the roles exchanged. This gives 27 counts per player. In
`X.XO.X.`, for example, X has a length-three segment with two stones and another with
one. O has a length-two segment with one stone. A line contributes at most two to any
one count, so 72 is a safe upper bound for each input.

Training derives the counts from the line patterns in existing feature records.
The 16 units gain 54 weights each at five knots, bringing the trainable parameter
count from 7,805 to 12,125. Folding the layer's input standardization into its
weights and biases turns each of its 16 biases into five values for export.

At load time the engine groups the 3,276 ternary line patterns by their count vectors.
There are 411 distinct vectors. For each ply it interpolates and rounds the weights
first, then computes each vector's contribution to all 16 units. This takes about
1.26 MiB per v3 net. Each evaluation can add one row per line to the unit sums
before applying the rectifier. Portable, 128-bit SIMD (including WebAssembly) and
512-bit SIMD paths use the same integer rows. V1 and v2 allocate none of these rows.

### The second ranking of `pattern-gain-v4`

V4 keeps all 85 inputs of v3, including its ranking by immediate gain. Its
second ranking estimates how much each empty square could score if the
lines through it develop. Both rankings feed the same 16 units.

For each player and empty square, consider every contiguous window of
length 2, 4, 5 or 6 through that square in each scoring direction. Skip
windows containing an opposing stone. With `s` friendly stones already in
the window, add `4 × 2^s` for a pair and `2^s` for a longer window. This
is the expected contribution in quarter points if the player takes this
square and each other empty square goes to either player with equal
probability. A window with no stones contributes to both players.

Call the sum `P` and the immediate gain in points `G`. The blended gain in
quarter points is `G + floor((3 × P + 2) / 4)`. This gives potential three
times the weight of immediate gain, as in move ordering. For the second
ranking, apply the [v2 ranking rule](#the-layer-of-pattern-gain-v2) to the
two blended gains. Append those 12 features, then the two largest blended
gains for the mover and the two largest for the opponent. Occupied squares
and missing ranks contribute zero. Keep ties, including equal first and
second gains. A blended gain can reach beyond 255, so the evaluator uses
the full precision when the swing will not fit in a byte.

The engine precomputes the two players' contributions for all 3,276 line
patterns. Training computes them from the same line codes already stored
in the feature files. The extra 16 weights per unit at each of five knots
bring the trainable parameter count to 13,405. Before integer rounding,
the exporter doubles each unit's folded weights and biases and halves its
output weight when the doubled values fit. The rectifier preserves the
floating-point prediction under this rescaling. It gives the input
weights an extra bit of precision at no cost during search.

## File format

All integers are little-endian. A net file is a fixed header, the design's tables, a metadata
block, and an integrity check:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 8 | Magic `POE2NET\0` |
| 8 | 4 | Container format version, `1` |
| 12 | 4 | Header size in bytes, `60 + 4 × table count` |
| 16 | 32 | Design identifier, ASCII, padded with zero bytes |
| 48 | 4 | Fixed-point fractional bits (`5`: scale 32) |
| 52 | 4 | Table count |
| 56 | 4 each | Element count of each table, in order |
| … | 4 | Metadata size in bytes |
| header size | … | Tables, in order, then metadata |
| end − 32 | 32 | SHA-256 of every preceding byte |

`pattern-gain-v1` has five tables: line knots (3 × u8), gain knots (5 × u8), intercepts per
ply (50 × i32), line weights (5,148 × i16, knot-major: `knot × 1716 + orbit`), and gain
weights (95 × i16, knot-major: `knot × 19 + feature`). The knots are part of the design and
must be 0, 28, 49 and 0, 12, 24, 36, 49, so the engine interpolates between phases with
constant divisors; a net with other knots needs a new design. Intercepts must lie within
±2^24, which keeps every evaluation inside the search's 32-bit window.

`pattern-gain-v2` has the same five tables and then three for its layer: biases (80 × i32,
knot-major: `knot × 16 + unit`), weights (2,480 × i16: `(knot × 16 + unit) × 31 + input`),
and output weights (16 × i16). Its fractional bits field is still 5.

`pattern-gain-v3` uses the same layout with 6,800 layer weights
(`(knot × 16 + unit) × 85 + input`). Its eight tables hold 12,189 values besides the knots.

`pattern-gain-v4` uses 8,080 layer weights
(`(knot × 16 + unit) × 101 + input`). Its eight tables hold 13,469 values besides the knots.

The metadata block is UTF-8 text of `key=value` lines, each ending in a newline, with keys
(`[a-z][a-z0-9_]*`) in strictly ascending order, so that one set of values has exactly one
encoding and exporting the same net twice gives the same bytes. `name` is required. Nets the
training workflow writes also record `parent` and `teacher` (names; `two-ply-closure` for a
teacher that is not a net), `corpus` and `corpus_digest`, `feature_binary_sha256`, `created`
(the UTC date the net was trained), and `training_report_sha256`.

The engine fills its lookup tables from a net once, when it loads it; search then reads them
exactly as it read the tables compiled from a header before, so evaluation, speed, and
results do not depend on where a net came from.

`training/minimax/src/poe2_training/net_file.py` reads and writes the same format.
