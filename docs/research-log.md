# Research log

Experiments that answered a question about what to try next, newest first. Each entry gives
the question, what was measured, and the conclusion drawn from it. Release notes are in
`CHANGELOG.md`; game results are in `eval/results.csv` and `models/`.

## 2026-12-21 — do both rankings beat the champion at equal time?

**Use `run4/g000`.** The [V4 evaluator](nets.md#the-second-ranking-of-pattern-gain-v4)
won its gate against `run3/g000`. A fresh generation taught by that winner
failed its gate. Stop this lineage at its first winner. The second result
does not establish a capacity limit or rule out a smaller gain from another
training recipe.

[Run4](../training/minimax/recipes/run4.toml) starts from the same data as
`run3/g002`. The 86,988 primary training boards have weight 1 and the
407,788 replay boards have weight 0.2. Keep the same optimizer, seed
20261220 and 4,000-step limit.
All 13,405 trained values at the selected step 3,800 matched the earlier
two-ranking experiment. Rescale each hidden unit before rounding when its
weights and bias fit. The exported predictions matched Python exactly
on 65,536 sample positions and 28,672 additional symmetry checks.

On the same 18,807 test positions the exported model reduced mean absolute
error from 1.2539 points for `run3/g002` to 1.1129 points. The earlier
experiments already examined this split. Measure playing strength separately
against the installed champion.

Both [gates](../eval/results.csv) played paired colors on shuffled
`holdout-v3` openings at 7 points, 100 ms per move, one thread, 64 MiB per
engine and six workers. Each paired test compared 0 and +20 normalized Elo
on one engine build, with 5% error rates and a cap of 2,000 games.
All counted games ended normally. The runner discarded ten games in flight
at each stop. The log likelihood ratio decides each gate. The paired 95%
confidence sequence estimates the score separately.

| Candidate | Opponent | W/D/L | Score | Paired 95% interval | Normalized Elo | Log likelihood ratio | Decision |
|---|---|---|---:|---:|---:|---:|---|
| `run4/g000` | `run3/g000` | 309/174/271 | 52.52% | 49.60–55.50% | +34.33 | +2.992 | Accept |
| `run4/g001` | `run4/g000` | 243/163/258 | 48.87% | 45.99–51.69% | −16.84 | −2.949 | Reject |

For `g001`, generate 16,000 new trajectories with `run4/g000` and seed
20261223. Keep the diversified first eight moves at temperature 2, the
canonical position split, 100k-node source searches, 1M-node labels and
the same replay source and weight. All 128,000 samples received labels.
The 124,773 distinct positions split into 87,319 training, 18,765
validation and 18,689 test boards. Among the 34,637 distinct noisy-search
boards, the split was 24,286 / 5,156 / 5,195. No primary holdout survived
in the 407,798 replay boards used for training.

Compare the two V4 exports on the same positions, removing any board used
for training or validation by either model. On 18,539 fresh test boards
the mean absolute error went from 1.1261 to 1.1235 points. On 18,637
of the older test boards it went from 1.1215 to 1.1200 points. Neither
small difference predicted a win at equal time.

**Search speed.** The second ranking adds a lookup of open lines for
both players and a second selection of the best squares at each leaf.
On the V4 reference net, vectorizing this work increased native throughput
by 1.7% on openings and 2.0% on middlegames. In Chromium 151 the
WebAssembly implementation went from 2.76 to 4.24 million nodes/s
after `d4 c3` and from 2.82 to 4.32 on the ten-stone position. These
are development builds based on 0.25.0 with identical V4 weights.

For the final comparison, use 0.26.0 with each champion, one thread,
64 MiB and the median of nine rounds. Native searches used 250k nodes
per position on one pinned core, 16 positions per set. The browser
used 650 ms per position. Its ten-stone position was
`a1 g7 d4 b6 f2 c3 e5 d2 d6 b4`. The table gives millions of nodes per second.

| Search | `run3/g000` | `run4/g000` | V4 rate relative to V3 |
|---|---:|---:|---:|
| Native, openings | 6.64 | 6.04 | 91% |
| Native, middlegames | 7.30 | 6.54 | 90% |
| Chromium 151, `d4 c3` | 4.79 | 4.19 | 88% |
| Chromium 151, ten stones | 4.92 | 4.26 | 87% |

At a fixed two million nodes in Chromium 151, the same 0.26.0 package
took 409 and 394 ms with V3, 479 and 463 ms with V4. Both finished
depth 13 on both positions. The native gate includes the cost of
evaluating V4. Browser playing strength was not tested separately.

With the same V3 file, 0.26.0 trailed 0.25.0 by 0.6–1.5% natively
and 0.4–1.2% in Chromium 151 on the first measurement. Repeat in
reverse order. The differences were +0.16% and −0.16% natively
(13 rounds), +0.29% and −0.64% in Chromium (11 rounds). Native
fixed-node answers agreed. In the package, all 66 requests and 188
progress reports matched for V3 against 0.25.0 and separately for the
V4 default against the explicitly loaded gate winner.

## 2026-12-21 — what limits learning on run3/g002?

**Prioritize how the net ranks moves.** Keep replay and the 1M
label budget. Giving a subset more weight improved the fit on those
boards and hurt generalization. Changing just 12 inputs reduced test
error more than doubling the hidden layer. The two new designs beat the
matched V3 control at equal nodes. Their equal-time gains remain
uncertain. Keep `run3/g000` installed.

**Give the revised labels more weight.** Reuse the boards and scores
from [the teacher experiment](#2026-12-21--does-a-deeper-teacher-help-v3-on-the-same-boards).
Raise the weight of all 16,384 sampled positions from 1 to 4 in both
the 1M and 4M fits. Keep the other primary weights at 1, replay at 0.2,
the original validation targets and training seeds 20261220–20261222.
The selected boards now carry 30.10% of the weight, up from 9.72%.
The 8,523 scores that actually differ carry 15.66%, up from 5.06%.

Measure mean absolute error in points on the same 2,048 held-out boards
searched at 16M, using integer evaluation before half-point rounding.
Each row shows a matched comparison of the labels on the selected boards.
Negative changes favor 4M. The intervals resample the 1,953 source games
10,000 times after averaging paired changes across the three seeds.

| Training mix | 1M | 4M | Change | Paired 95% interval |
|---|---:|---:|---:|---:|
| Original | 1.1768 | 1.1751 | −0.0017 | −0.0071 to +0.0040 |
| Fourfold weight | 1.1993 | 1.1897 | −0.0097 | −0.0206 to +0.0014 |
| Original weights without replay | 1.2363 | 1.2347 | −0.0017 | −0.0112 to +0.0079 |

All three seeds got more benefit from the deeper labels at weight 4.
The extra improvement was 0.0080 points, with a paired interval from
−0.0031 to +0.0193. On average the stronger labels recovered less than
half of the 0.0226-point cost of reweighting the original labels.

The net fit the upweighted positions more closely. With 1M labels,
their error fell from 1.0783 to 0.9572, while error on the other
35,524 unsolved primary training boards rose from 1.0890 to 1.1251.
On the original 18,807 test boards, mean error was 1.2680 with the
original weights, 1.2835 with extra weight on the 1M scores and
1.2851 with extra weight on the 4M scores.

With both nets at weight 4, the 4M variant (`2fb44ed3a85c`) scored
**49.44%** against the 1M control (`59132af9c351`), with 300 wins,
191 draws and 309 losses. The paired 95% confidence sequence was
46.68–52.21%. Both used training seed 20261220 and build
`000487-55d0a8ed2689`. Six workers played both colors of 400 shuffled
`development-v3` openings at 7 points, seed 20261225, 100 ms per move,
one thread and 64 MiB. All games ended normally.

**Remove the older data.** Drop the 407,788 training positions from
`run2/g000` entirely. Those were labeled at 5M by `run1/g002`. Fit both
label sets with equal weights on the remaining 86,988 primary boards.
Dropping replay changed the benefit of the deeper scores on the 16M
sample by less than 0.00001 points (95% interval −0.0105 to +0.0106).
With 1M labels, training error fell from 1.1822 to 1.1690, but test
error rose from 1.2680 to 1.3530 and error on the 7,568 solved boards
rose from 1.4554 to 1.5610. Replay helped generalization in this setup.

**Test capacity and inputs.** Restore the original weights and labels.
Use the production lookup trainer, Huber loss, optimizer, split, replay
exclusions and validation checkpoint rule. Measure test errors on the
18,807 `g002` test boards. For a second population, keep the 29,456 test
boards in `run3/g001` absent from both the entire `g002` corpus and
`run2/g000` replay under all board symmetries. Both populations have
been used for research. Different positions from a game can cross
splits in `g002`.

V3 ranks squares by the sum of both players' immediate gains. The
[search move order](../engines/minimax/src/search.cpp) suggested looking
at future scoring opportunities through each square.
For each side separately, count unblocked windows of length 2, 4, 5 and
6 through a legal square. Give them 2, 2, 4 and 8 points respectively,
halving each contribution for every other empty cell in its window.
Blend three parts of this estimate with one part of the side's immediate
gain. Rank by the two sides' sum, breaking ties by own blended gain.

- **Replace ranking.** Round each side to half points, cap at 255
  half points and compute the same [12 ranking inputs](nets.md#the-layer-of-pattern-gain-v2).
  Keep 85 inputs, 16 units and 12,125 learned parameters.
- **Add square inputs.** Keep all V3 inputs. Append the new 12 rankings
  and the two highest blended gains for each side, using quarter points.
  This gives 101 inputs, 16 units and 13,405 learned parameters.

| Three-seed mean error in points | Primary training | Test | Solved | 16M | Earlier g001 |
|---|---:|---:|---:|---:|---:|
| Standard V3 | 1.1822 | 1.2680 | 1.4554 | 1.1768 | 1.0521 |
| 32 units, same inputs | 1.1402 | 1.2616 | 1.4401 | 1.1776 | 1.0460 |
| Replace ranking | 1.0976 | 1.1781 | 1.3092 | 1.1386 | 0.9887 |
| Add square inputs | 1.0539 | 1.1312 | 1.2282 | 1.1116 | 0.9493 |

Doubling the width reduced error more on the training boards than on
unseen ones. Replacing the ranking reduced test error in every seed
with the same number of parameters. Adding the inputs improved it
further. The paired 95% intervals for the test error reductions in
points were 0.0018–0.0112, 0.0780–0.1018 and 0.1249–0.1482 respectively.
The last two designs gained most at plies 32–46, where error fell from
1.4529 to 1.3074 and 1.2266.

Two exploratory fits used just seed 20261220. Raising the limit to
8,000 steps reproduced every recorded checkpoint through step 4,000.
Step 7,925 was best on validation, with test error 1.2649
against that seed's 1.2636 control. Including 76,093 additional
`run3/g001` training positions at weight 1 with the usual exclusions
and replay at 0.2 gave 1.2628. These changes showed little benefit
on this test.

**Measure rounding separately.** Test errors before quantization were
1.2656 for V3, 1.1651 with replacement and 1.1169 with added inputs.
In a separate validation check on the first seed, double each unit's
weights and bias and halve its output weight before rounding. This
preserves its floating-point function. Integer validation error fell
from 1.1907 to 1.1806 and from 1.1365 to 1.1265 respectively.
The games below use the original scales without this adjustment.

**Measure strength.** Build each prototype alongside V3 in an isolated
native binary using the same search as `55d0a8ed2689`. Compare the
original training seed with archived `run3/g002` (`ed08502d01b1`),
the matched control. Python and C++ agreed on all 124,574 evaluations
for each candidate. All eight transforms of 2,048 boards agreed.
The control matched the production build on 18,807 test evaluations
and 32 fixed-node searches.

On one pinned core, alternate the two nets for seven rounds of 250k
nodes per position. The replacement (`446051f2e931`) kept 96.3% of
V3's median node rate on 16 openings and 94.4% on 16 middlegames.
The augmented net (`65879e92874e`) kept 89.2% and 89.9%. These rates
include one process launch per 16 positions. The prototypes use AVX-512
on this machine. Other CPUs and WebAssembly were not measured.

For each comparison use both colors of the same 600 shuffled
`development-v3` openings, seed 20261226, at 7 points, one thread,
64 MiB per engine and six workers. Use the fixed sample even if
the runner's sequential statistic crosses a boundary.

| Probe against g002 | Per move | W/D/L | Score | Paired 95% confidence sequence | Normalized Elo |
|---|---|---|---:|---:|---:|
| Replace ranking | 150k nodes | 501/275/424 | 53.21% | 50.64–55.88% | +39.8 |
| Add square inputs | 150k nodes | 511/251/438 | 53.04% | 50.52–55.64% | +38.6 |
| Replace ranking | 100 ms | 462/292/446 | 50.67% | 48.17–53.22% | +8.6 |
| Add square inputs | 100 ms | 485/273/442 | 51.79% | 49.49–54.17% | +24.7 |

All 4,800 games ended normally. These development comparisons used
the same openings in the same order. The two probes played separate
matches against `g002`. The augmented design's timed score was 1.13
percentage points higher, with a paired bootstrap interval of −0.75
to +3.04 points (10,000 resamples of openings, seed 20261227).
Both the budget and how it is enforced change between 150k nodes
and 100 ms, so the score difference cannot be attributed to throughput
alone. None of these matches was a promotion gate.
The scripts, fits, prototype binaries and game records are local to
`build/mm3-learning/`, with the reused labels in `build/mm3-teacher/`.

**Next trial.** The augmented model gave the lowest prediction errors
and the best timed estimate. Reduce the cost of calculating both
rankings and compare at equal time against the installed `run3/g000`
before deciding on a new generation.

## 2026-12-21 — does a deeper teacher help V3 on the same boards?

**Keep `run3/g000` installed and the 1M budget for now.** The deeper
labels agreed more closely with a 16M search. The trained net showed
little change in prediction error or in play against archived `g002`.
This test changed a subset of the labels and leaves the effect of
relabeling every board open.

**Change only the training scores.** Both fits used the settings from
the [run3/g002 recipe](../training/minimax/recipes/run3.toml), including
the same board orientations, splits, 4,000 training steps and validation
labels. All [label searches](labeling.md) used `run3/g000` on build
`000487-55d0a8ed2689`, one thread per board, 16 MiB and terminal-depth
parity. Repeating 512 searches at 1M nodes reproduced the original
scores, moves, depths and node counts.

Sample without replacement among boards still unsolved at 1M. In primary
feature order, draw 16,384 of 51,908 training boards, then 2,048 of 11,239
test boards with NumPy `default_rng(20261223)`. Search both samples at 4M.
Search the test sample at 16M for evaluation only.

The training searches took 18m15s with 12 workers and used 3.88 times
the original nodes on those boards. They gained 1.80 plies on average,
solved 1,061 boards and changed 8,523 scores. The mean absolute change
was 0.3385 points across all 16,384 boards. With 86,988 primary boards
and 407,788 replay boards at weight 0.2, the changed scores carried
**5.06% of training weight**.

**Check the teacher.** On the test sample, 4M came closer to 16M on
792 boards, farther on 262 and tied on 994. The searches share their
early iterations. The 16M score is exact only on the 204 boards it
solved. The table gives mean absolute errors for overlapping subsets.

| Reference boards | Count | 1M error (points) | 4M error (points) |
|---|---:|---:|---:|
| All | 2,048 | 0.4697 | 0.2937 |
| 16M selected a deeper result than 4M | 1,648 | 0.4857 | 0.3650 |
| Solved by 16M | 204 | 0.4853 | 0.1422 |
| Solved at 16M and still unsolved at 4M | 68 | 0.5368 | 0.4265 |

**Check what V3 learned.** Fit both sets of targets with seeds 20261220,
20261221 and 20261222. The first control reproduced every parameter of
archived `g002` at step 3,875. Python and C++ agreed for all six nets on
all 18,807 test boards. Errors use engine values before half-point rounding.
On the 2,048 boards with a 16M reference, mean absolute error went from
**1.1768 to 1.1751 points**. The three paired changes were −0.00371,
+0.00018 and −0.00146. The mean change was −0.00166 with a 95% interval
of −0.00712 to +0.00399. For this interval, average changes across seeds
per board and resample the 1,953 source games 10,000 times. It describes
uncertainty over positions for these three fits.
Different boards from a game can appear in different splits.

On the 204 newly solved test boards the error went from 1.7545 to 1.7592.
On the separate 7,568 test boards already solved at 1M it went from
1.4554 to 1.4535. Where a 4M label differed from 1M, the prediction
moved an average of 0.046 points in the direction of the change on
training boards and 0.005 points on test boards.

**Play a fixed development match.** Both nets used the original training
seed (20261220). The variant (`962833aaca40`, step 3,750) scored **49.875%**
against `run3/g002` (`ed08502d01b1`), with 308 wins, 182 draws and
310 losses. The paired 95% confidence sequence was 47.04–52.74%, with
an estimate of −1.72 normalized Elo. Six workers played both colors
on 400 shuffled `development-v3` openings at 7 points, seed 20261223.
Both engines used the same build, one thread, 64 MiB and 100 ms per
move. All games ended normally. This comparison used a fixed sample
outside the gate ledger.

**Possible follow-up.** Reuse these labels and give the same 16,384
boards more weight in both fits. That would test whether their small
share of training limited the benefit of more accurate labels.

## 2026-12-21 — do more diverse openings and position splits improve minimax?

**Keep `run3/g000`.** [`run3/g002`](../models/index.csv) scored **48.82%**
against its teacher, with 269 wins, 165 draws and 286 losses in the
[gate](../eval/results.csv). At 360 opening pairs the sequential test
accepted the null (LLR −2.952, boundary −2.944, both error rates 5%).
That rejects the targeted +20 normalized Elo gain. The estimate was
−14.8 normalized Elo, with a paired 95% score confidence sequence of
45.49–52.10%. Equal strength remains plausible.

Both nets used build `000487-55d0a8ed2689`, one thread, 64 MiB and
100 ms per move. Six workers played both colors on shuffled `holdout-v3`
at 7 points, seed 4495691778570849035. All 720 counted games ended normally.
The runner discarded ten games in flight at the stop. The archived net
is `ed08502d01b1`, selected at step 3,875.

**Change generation and splitting together.** The [recipe](../training/minimax/recipes/run3.toml)
kept `g001`'s V3 architecture, initialization seed, 4,000 steps and
`run2/g000` replay at weight 0.2. A fresh seed (20261222) generated 16,000
games and 128,000 samples. `run3/g000` taught both search moves (100k
nodes) and labels (1M nodes). Every noisy-search game used the new
[opening rule](position-source.md#what-is-sampled) for eight moves, then
resumed 15% random moves. Policy weights stayed 30/20/20/30.

**Choose the temperature.** Replay the first 768 search game IDs of
that seed with each setting. Count boards after eight moves, merging
rotations, reflections and move orders. Estimate the absolute lead at
7 points with a clean `g000` search. The initial screen used 100k nodes.
A second check used the full label budget and terminal-depth parity.

| First eight moves | Distinct boards | Most common board | Mean lead at 100k | Mean lead at 1M | Over 5 points at 1M |
|---|---:|---:|---:|---:|---:|
| Original 15% noise | 397 | 225 | 3.92 | 3.88 | 226 |
| Temperature 1 | 364 | 60 | 0.83 | 0.83 | 1 |
| **Temperature 2** | **610** | **10** | **1.50** | **1.47** | **11** |
| Temperature 4 | 713 | 4 | 1.99 | 1.97 | 35 |

Temperature 2 gained variety over 1 and kept more openings close than 4.
The teacher also chose the moves, so these estimates measure its own
assessment. The gate measures strength.

**Check all search games.** Replay through move 12 reproduced every saved
board in that range, 8,051 checks for `g001` and 7,874 for `g002`. Restricting
early moves to five lines reduced the number of distinct move-four boards
from 527 to 317. By move eight it rose from 1,786 to 2,422. The most
common board at move eight fell from 1,413/4,843 games (29.18%) to
64/4,729 (1.35%). Two games chosen without replacement reached the same
board there with probability 8.59% and 0.11% respectively.

**Measure the split separately.** Applying both rules to the same sampled
boards isolates the effect of splitting on training counts. Bold marks
the number of unique primary boards actually used for training.

| Corpus | Training by connected games | Training by position | Two largest connected groups |
|---|---:|---:|---:|
| `g001` | **76,507** | 85,767 | 1,105 and 1,058 games |
| `g002` | 89,957 | **86,988** | 899 and 797 games |

The new corpus had 3,426 duplicate records, down from 5,421. The old split
would still move large groups together. With [position splitting](position-source.md#frozen-splits-and-duplicates),
the new training mix included 24,206 search boards, up from 14,373.
Replay excluded 436 primary holdouts and 952 duplicates, leaving 494,776
unique training boards. No training board overlapped the 18,779 validation
or 18,807 test positions. Different boards from the same game can cross
splits, so offline errors can be optimistic.

**Compare errors on the same boards.** Evaluate both nets on each primary
test set after excluding positions present anywhere in the other primary
corpus or in replay. C++ and Python predictions agreed. With the training
report's half-point rounding, mean absolute error in points fell from
1.3609 to 1.3545 on the 16,098 older boards and from 1.2776 to 1.2549
on the 18,479 newer ones. Pooled over both sets it fell from 1.3164
to 1.3013. Before rounding the pooled errors were 1.3228 and 1.3092.

**Next trial.** Keep the position split for stable coverage. The new openings
were more diverse, and the candidate fit the labels better. Neither this
trial nor `g001` established a playing gain from another generation taught
by `g000`. Before repeating a full generation, test a stronger teacher on
the same boards with the architecture, split, replay and seed fixed.

## 2026-12-20 — does a second v3 generation improve minimax?

**Keep `run3/g000`.** In its [gate](../eval/results.csv) against that parent,
`run3/g001` won 395, drew 218 and lost 407, scoring **49.41%** (−7.9 normalized
Elo, paired 95% confidence sequence 46.84–52.05%). The sequential test of
0 against +20 normalized Elo accepted the null at 510 pairs (LLR −3.034,
lower boundary −2.944, both error rates 5%). The gate rejected the target
gain. Equal strength remains plausible.

Both nets played on build `000483-e716b842d109` with one thread, 64 MiB
and 100 ms per move. Six workers played both sides of shuffled `holdout-v3`
openings at 7 points with seed 1863469849630960222. All 1,020 counted games
finished normally. The runner discarded ten games in flight at the stop.

**Repeat the [recipe](../training/minimax/recipes/run3.toml).** Keep the v3
architecture, training seed, 4,000 steps and `run2/g000` replay at weight
0.2. Replace the primary corpus with 128,000 samples from 16,000 fresh
games, using `run3/g000` for search and labels. Keep the same policy mix,
100k nodes for search moves and one million nodes per label. The trainer
selected step 3,725. The [archived candidate](../models/index.csv) is
`a36cda7faef9`.

**The split changed the mix.** The [source generator](position-source.md#frozen-splits-and-duplicates)
keeps games connected by a shared position together, including rotations and
reflections. The two largest groups in the old primary corpus both went
into training (13,047 unique positions). Both large groups in the new
corpus went into test (13,480). The other training groups supplied 76,499
and 76,507 positions respectively.

| Unique primary training positions | `g000` | `g001` |
|---|---:|---:|
| Noisy search | 27,701 | 14,373 |
| Other three policies | 61,845 | 62,134 |
| Total | 89,546 | 76,507 |

**Check on common positions.** Score both exported nets on each primary
test split after excluding every position found in the other primary corpus
or in replay, including symmetries. C++ and Python agreed. With the training
report's half-point rounding, mean absolute error in points went from
1.3617 to 1.3585 on the 16,073 old positions and from 1.0497 to 1.0515 on
the 29,360 new ones. The two changes cancel exactly across 45,433 positions.
Before rounding, the pooled errors were 1.1677 and 1.1670 points.

For the next trial, check the unique training count by policy before
spending time on labels. Aim for comparable noisy-search coverage while
keeping connected games together. This gate changed the teacher, sampled
positions and training mix together, so it cannot isolate the teacher's effect.

## 2026-12-20 — how much did 0.25.0 gain over 0.24.0?

**Minimax scored 60.825% in the [2,000-game release comparison](../eval/results.csv).**
Build `000480-57416bcb68c5` won 1,016, drew 401 and lost 583 against
`000458-ef475ce09f8e` (+126.3 normalized Elo, paired 95% confidence
sequence 58.69–63.10%). Of 1,000 opening pairs it won 379, split 553
and lost 68. The match went the full distance, with seed 11407220938742114167.
This measures the new move ordering, pruning, speed work and net together.
The [net gate](#2026-12-20--does-the-production-segment-layer-beat-the-installed-net)
holds the search fixed.

**Chromium 151.** The 0.25.0 package won 85, drew 31 and lost 48 against
the 0.24.0 package, scoring 61.28% (paired 95% sequence 55.28–68.25%).
On seed 2026122051 the sequential test of 0 against +20 normalized Elo
accepted the alternative after 82 pairs (LLR 2.947, boundary 2.944).
Give the longer native match more weight when estimating the size of the gain.

Both matches used the built-in nets, one thread and 64 MiB per engine,
100 ms per move, both colors on shuffled `holdout-v3` at 7 points and six
workers. The browser match used the native runner with a separate Chromium
instance for each engine. Each engine loaded the packaged WebAssembly, warmed
up and reset between games. The runner allowed 30 seconds for startup and
the driver checked every analysis against a one-second limit. All counted games in both matches
finished normally. Replaying the browser moves reproduced every score.

**Speed.** Run seven interleaved rounds on one pinned native core with
64 MiB, 250k nodes per position and 16 positions per group. Count process
startup once per group. The production build with v3 searched 6.70M nodes/s
in openings and 7.34M in middlegames. The development trial with those
weights reached 6.58M and 7.16M. The production build with v2 reached
7.08M and 7.74M. The previous release with v2 reached 6.94M and 7.16M.
The two v3 implementations gave identical fixed-node results. Changing
nets or search versions can change the tree. On a separate 17-round check
with the v1 net `run1/g002`, the builds before and after adding v3 agreed
at fixed nodes and the median rates were within 0.4% on both groups.

In Chromium 151, alternate the two packages and a control loading the old net
on the new search. Use one thread and 64 MiB. Warm up first, take medians
over nine rounds on fresh engines and reset before the two-million-node
search. The second position is `a1 g7 d4 b6 f2 c3 e5 d2 d6 b4`.

| Position | Package | Nodes in 1 s | Depth | Time to depth 12 | Time for 2M nodes | Depth at 2M |
|---|---|---:|---:|---:|---:|---:|
| `d4 c3` | 0.24.0 | 5.15M | 12 | 482 ms | 362 ms | 11 |
| `d4 c3` | 0.25.0 with `run2/g000` | 4.89M | 14 | 130 ms | 392 ms | 13 |
| `d4 c3` | 0.25.0 | 4.67M | 14 | 125 ms | 410 ms | 13 |
| 10 stones | 0.24.0 | 5.10M | 12 | 530 ms | 382 ms | 11 |
| 10 stones | 0.25.0 with `run2/g000` | 5.13M | 14 | 118 ms | 378 ms | 13 |
| 10 stones | 0.25.0 | 4.85M | 14 | 129 ms | 398 ms | 13 |

With fresh browser workers the first one-second search went from 5.03M
to 4.61M nodes after `d4 c3`, and from 5.02M to 4.78M after ten stones.
The extra segment lookups cost throughput. The new search reached greater
depth at either budget and both matches include the inference cost.

The package passed the isolated and non-isolated thread checks in Chromium
151, Firefox 153 and WebKit 26.5. At 16 MiB of hash, the memory stress runs
succeeded with the WebAssembly heap capped at 22 MiB on one thread, 53 MiB
on 16 threads and 88 MiB with all board sizes on one thread. The respective
allowances are 32, 62 and 96 MiB. Local measurements and browser transcripts
are in `build/v3rel/`.

## 2026-12-20 — does the production segment layer beat the installed net?

**Install `run3/g000`.** Its [gate](../eval/results.csv) against `run2/g000`
on build `000477-2d29c516354f` stopped at 426 games. It scored **54.11%**
with 177 wins, 142 losses and 107 draws. The paired 95% confidence sequence
was 50.1–58.3%. The sequential test of 0 against +20 normalized Elo crossed
its upper boundary (LLR 2.952, boundary 2.944, both error rates 5%).
All counted games ended normally. Ten games already dispatched at the stop
were discarded.

Both engines used one thread, a 64 MiB table and 100 ms per move. Six
workers played both sides of 213 shuffled `holdout-v3` openings with
a 7-point handicap and seed 9433632950730042019. Changing only the net
on the same build charges each side for its inference time.

**Training.** The [run3 recipe](../training/minimax/recipes/run3.toml)
reused the two authenticated feature files, seed and training weights
of `run2/g001`. The production trainer selected step 3,800 and reproduced
all the quantized tables of the development trial `179325c227b0`.
The exported net `459a091a65d0` has the new name and training provenance.
Python and C++ agreed on all 65,536 validation samples and 28,672
transformed positions.

**Inference.** Instead of accumulating a histogram at each leaf, project
each scoring line into the 16 units at load time. The 3,276 patterns
have only 411 distinct histograms. Seven alternating rounds at 250k nodes
on each of 16 openings and 16 middlegames gave 6.65M and 7.28M nodes/s
with the compact rows, against 6.53M and 7.15M with the trial, on one
pinned core and 64 MiB. Keeping a row for every pattern took about
10 MiB instead of 1.26 MiB and ran at 6.59M and 7.15M. All searches
returned identical fixed-node results across these implementations.

## 2026-12-20 — do counts of open segments help minimax at equal time?

**Take the segment layer to a direct gate against the installed net
before starting another generation.** It beat v2 on identical labels
with both sides charged for search time. The separate gate for the new
v2 generation against the incumbent was inconclusive.

**Screen on the old split.** Keep the v2 additive tables and its
16-unit layer. Add 54 inputs to the layer's 19 gain summaries and
12 ranking features. For each player, cut each of the 36 scoring lines
at enemy stones. Count maximal spans by length (2 through 7) and
friendly stones (1 through the length). This gives 27 counts per side,
in side-to-move order. The five layer knots and integer scales stay
the same. Trainable parameters rise from 7,805 to 12,125.

Use the same 409,176 training positions, seed 20261121 and lookup
settings as `run2/g000`. On 74,375 validation positions, mean absolute
error after quantization fell from 1.455 to 1.379 **points** (5.23%).
Every phase improved, most at plies 19–24 (7.66%). Both fits selected
step 3,950. Leave the old test split out of the screen.

**Fresh labels.** The [g001 recipe](../training/minimax/recipes/run2.toml)
used `run2/g000` on `ad0261cd232c` for mixed trajectories and labels.
Sample eight positions apiece from 16,000 games. Use 100k nodes for
the search policy and up to one million per label with 16 MiB.
Labeling took 21 minutes on two shards at a time with six workers each.
All 128,000 positions got labels and 50,471 reached terminal depth.
Deduplication left 89,546 training positions, 16,939 for validation
and 16,387 for the sealed test.

**Matched training.** Give each fresh training position weight 1
and each of 407,840 retained `g000` training positions weight 0.2.
Drop 960 older training duplicates and 376 older records that collide
with fresh validation or test positions. Both models use the same
dataset digests, counts, weights, lookup method, seed 20261220,
optimizer settings and 4,000-step limit.

The v2 and v3 fits selected steps 3,900 and 3,800. V3 lowered
quantized mean absolute error in all eight ply buckets on both
splits. In points, validation fell from 1.406 to 1.341 (4.65%) and
sealed test from 1.415 to 1.359 (3.99%). On test positions with
terminal labels, error fell from 1.651 to 1.592. For the others,
it fell from 1.259 to 1.204.

**Cost.** On one pinned core with 64 MiB, alternate the two nets
for seven rounds at 250k nodes per position. On 16 openings the
median rate fell from 7.12 to 6.58 million nodes/s (7.5%) and on
16 middlegames from 7.64 to 7.16 (6.4%). The rates include startup
once per group. Different nets can search different trees.

**Game tests.** Play each opening in both colors with a 7-point
handicap, 100 ms per move, one search thread and 64 MiB per engine.
Use six match workers.

On 1,000 shuffled `holdout-v3` openings (seed 1689845861642361467),
v2 `run2/g001` scored **51.25%** against `run2/g000` with 805 wins,
755 losses and 440 draws. The [gate](../eval/results.csv) reached
its 2,000-game cap at +15.3 normalized Elo and LLR 1.731, below
the acceptance boundary of 2.944. Its decision was `continue`.
All games ended normally.

In a fixed-length comparison on 1,000 shuffled `development-v3`
openings (seed 2026122031), the v3 trial `179325c227b0` scored
**53.675%** against the matched v2 `dc45bbcae000`. It won 843,
lost 696 and drew 461, all normal. The paired 95% confidence
sequence was 51.7–55.7% and the estimate was +46.2 normalized Elo.
Both sides used the same experimental binary. This development
comparison carries no installation decision. The opponents and
opening books differ between the two matches, so the estimates
cannot be added.

**Reproduction.** The isolated trial in `build/mm-next/experiment/`
on the training host uses the release search and a single native
binary for v2 and v3. Each line pattern indexes a row of 54 byte
counts. Sum the rows and apply the interpolated weights in pairs with
AVX-512. The binary reproduced all 644 control searches with the
existing evaluators. For each v3 net, C++ and Python agreed on
65,536 positions and 28,672 transformed copies. The trial omits
portable and WebAssembly implementations. At this stage the installed net was still
`run2/g000`.

## 2026-12-20 — how much of the fixed-node slowdown can we recover?

**Probe before playing the move.** The child's key and legal squares
suffice for a table cutoff. Defer the board update until the probe fails
to settle the node. Also score open lines a direction at a time on
AVX-512 VBMI and BW when at least 20 squares need scoring and none are
equivalent by symmetry. Keep scalar lookups for smaller lists. Updating
a second set of scores incrementally cost too much on the many nodes
that try only a few moves.

**Same search.** Compare with `86eaa783e8be`, one thread and `run2/g000`
unless stated otherwise. All 644 searches matched byte for byte,
including diagnostics. Use `development-v3` openings at 150k nodes and
random games (seed 1220, every fourth ply) at 30k nodes or depth three.
Include runs with no table, no symmetry, `run1/g002`, `static` or
`two-ply-closure`. The 1,500-game stress runs on one and four threads
checked 37,862 exact results with no failures.

**Speed.** Seven interleaved native pairs on one pinned core, including
startup. With 16 MiB, median throughput rose 7.3% on six openings,
4.9% on seven middlegames (230k nodes each) and 4.0% on eight
29-stone positions (170k each). With 64 MiB and two million nodes
on `d4 c3` and the ten-stone opening it rose 3.1% and 3.5%.

In Chromium 151 with 64 MiB, nine interleaved rounds on those two
openings gave 4.5% and 2.7% more nodes in a fresh worker's first
second. After reset the same two million nodes took 392 and 378 ms,
down from 413 and 398 ms. All fixed-node results matched.

A separate nine-round comparison with v0.24.0 puts that in context.
The two million nodes took 390 vs 369 ms on `d4 c3` and 380 vs 388 ms
on the ten-stone opening, reaching depth 13 instead of 11 on both.
One second reached 14 instead of 12. The [extra internal nodes](#2026-12-20--does-fixed-node-minimax-follow-the-winning-search)
still cost time on the first opening.

## 2026-12-20 — does fixed-node minimax follow the winning search?

**Use the [timed winner](#2026-12-20--how-many-replies-does-timed-minimax-need-near-a-leaf)
for node budgets too.** The decision rests on the 100 ms `holdout-v3` gate
at 7 points for `000468-5a211faa318e`. There was no separate fixed-node
strength test. Node search 3 uses the same open-line order and limits of
four and eight replies below the root. One difference matters for labels.
With a node limit the last depth goes straight to full verification, even
with a clock. An explicit depth uses the new order and searches every
move at full depth until cutoff.

**Replay.** In a copy of the gated engine, force its timed search under
a node budget. Before the last depth all 212 searches at 20k, 100k or
200k nodes matched node search 3 with and without a clock, including
diagnostics and principal variations. Use 60 `development-v3` openings
and 40 random middlegames (seed 2026122030) with `run2/g000`, then
subsets with `run1/g002`, both other evaluators, no table or no symmetry.
The 100 default searches matched WebAssembly after reset. Adding 20 late
positions to each configuration gave 332 full depth-four scores, all
unchanged. Tied moves and node counts can change.

**Labels.** On those 120 positions, use 100k nodes, 16 MiB and both
`pattern-gain` and `two-ply-closure`. All 240 teacher records matched
direct searches at both the deepest and the selected training depth.
Forty reached terminal depth. One and four workers wrote identical
label files. The exactness stress test checked 37,748 exact results over
1,500 games each on one and four threads with no failures.

**Browser cost.** Repeat the timed study in Chromium 151 with one thread,
64 MiB and nine interleaved rounds. On `d4 c3` and the ten-stone opening
the node counts at every common timed depth matched the gated build.
Median times to depth 12 fell from 145 and 129 ms to 137 and 122 ms.
Both builds reached depth 14 in one second. Against v0.24.0 the new
search visited 7% and 4% fewer nodes per second in a fresh worker.

After reset, two million nodes reached depth 13 on both openings,
up from 11 in v0.24.0. Median times rose from 369 to 406 ms and
383 to 393 ms. The same node count buys a different mix of work.
Subtract table cutoffs and leaf evaluations from the native node counts.
The search expanded 558,379 internal nodes instead of 326,392 on
`d4 c3` and 620,748 instead of 386,933 on the ten-stone opening.

## 2026-12-20 — how many replies does timed minimax need near a leaf?

**Keep the open-line order and limit replies near the leaves in
timed play.** With the same `run2/g000` net, minimax `000468-5a211faa318e`
scored **57.14%** against the speed-only build `000465-75962e7e7096`
in the [holdout gate](../eval/results.csv). On 126 shuffled
`holdout-v3` openings in both colors it won 115 games, lost 79 and
drew 58. Both engines played at 7 points with 100 ms per move, one
thread and 64 MiB. The runner used six workers and seed 13126336958453205210.
All 252 counted games ended normally. The runner discarded ten games
already in flight at the stop.

For 0 against +20 normalized Elo the log-likelihood ratio reached
3.005, above the 2.944 threshold for `accept_alt`. The estimate was
+81.39 normalized Elo, with a paired 95% confidence sequence of
51.53–63.45% on the game score. The early stop leaves the size of
the gain uncertain.

The [previous trials](#2026-12-20--do-deeper-reductions-or-principal-variation-search-help-minimax)
left the last two plies alone. They can be expensive. With 30 empty squares
a node one ply from the horizon may need 30 evaluations to show that
none of the moves improves the bound. Try just the first four moves
there and eight with two plies left. Always keep the cached move first,
count it toward the limit, and count only distinct children searched.
Leave the root, fixed-depth and fixed-node searches and the final
verification of perfect play free of these limits.

**What to put first.** A square matters both for the points a player can
take there and for those the opponent could take. Their sum is the swing.
For a longer view, count unblocked segments through the square, too.
A run of length two or longer scores exactly two per adjacent pair
plus two for every contained segment of length four, four for length
five, eight for six and sixteen for seven. For example, a five scores
eight from pairs, four from its two fours and four from the five.

For ordering, give each other empty cell an independent half chance
of contributing to each side's run. Sum the expected contributions for
the two possible owners of the move. Count lengths two, four, five and
six. Omit sevens and singleton adjustments in this estimate. Blend three
parts of that estimate with one part immediate swing, which does account
for sevens and singletons. This uses the line patterns the search already
maintains. It needs no fitted weights.

Compare with the move picked at 5M nodes by `run1/g002`, the teacher
of `run2/g000`. Explore the segment lengths, discount and blend on every
twelfth training record (34,098 positions), then check the other
375,078. No table or history, ties by square index. These are agreement
rates with one move chosen by an earlier search. Other moves can be as good.

| Order | First | First four | First eight | Mean rank | First four at plies 4–11 |
|---|---:|---:|---:|---:|---:|
| Mover's gain | 24.72% | 51.51% | 67.75% | 7.94 | 17.45% |
| Swing | 39.22% | 68.09% | 81.59% | 5.38 | 24.32% |
| Open lines and swing | 64.87% | 93.86% | 99.48% | 1.79 | 86.81% |

**Development matches.** Each trial played the current speed-only
minimax (`000465-75962e7e7096`, identical to `000459-23689ed655cd`)
on the same 400 shuffled `development-v3` openings in both colors,
seed 2026122021. Use 20 ms per move, `run2/g000`, 7 points, one thread,
64 MiB and six workers. Intervals are paired 95% confidence sequences
for each match. The trials share openings, so use them to choose a
candidate and reserve `holdout-v3` for its gate. Depths are means from
separate cold 100 ms searches of the same 72 openings and 72 middlegames
as the [swing trial](#2026-12-20--does-blocking-belong-in-minimax-move-ordering).

| Order and history | Limits from the leaf | Opening / middle depth | W–L–D | Score | Interval |
|---|---|---:|---:|---:|---:|
| Current | None | 10.0 / 12.2 | — | — | — |
| Mover's gain | 4, 8 | 10.99 / 12.58 | 209–436–155 | 35.81% | 31.6–39.9% |
| Swing | 4, 8 | 11.04 / 12.86 | 343–299–158 | 52.75% | 48.7–56.8% |
| Swing, penalize all misses | None | 10.06 / 12.08 | 327–304–169 | 51.44% | 47.9–55.0% |
| Swing, penalize all misses | 4, 8 | 11.15 / 12.94 | 357–278–165 | 54.94% | 51.3–58.7% |
| Open lines | None | 10.14 / 12.19 | 333–282–185 | 53.19% | 49.5–57.0% |
| Open lines | 4, 8 | 11.19 / 12.97 | 365–252–183 | 57.06% | 53.4–60.8% |
| Open lines, 4× weight | 4, 8 | 11.17 / 12.90 | 365–273–162 | 55.75% | 51.9–59.7% |
| Open lines, 4× weight | 2, 4, 8, 16 | 11.63 / 13.50 | 378–237–185 | 58.81% | 55.4–62.4% |

The swing trials take the mean of both gains, at 4,096 per point plus
history. The open-line trials average the two players in the
same way. The 4× trials quadruple the contribution of this blend
relative to history. The two penalty trials reward a cutoff by
`min(4096, 16 × depth³)` and penalize each move tried before it by the
same amount, damping each update as the score approaches its limit. Other trials
keep the old reward and the small penalty on just the last miss.

Limiting replies without improving the order lost badly even though
the search went deeper. With open lines alone the fraction of opening
alpha-beta cutoffs on the first move rose from 93.1% to 99.4%. The mean
depth rose only about an eighth of a ply. Where there was no cutoff the
engine still tried every move. Limiting replies to four and eight there
added another ply. All 6,400 games finished normally.

**Endgames.** Sample 80 positions with each of 16, 17 and 18 empty
squares from the noisy-search training records of `run2/g000` (seed
2026122022). Give each search 100 ms from a fresh game. Separately
solve the position with a full-depth search by the original
`two-ply-closure` engine. When a timed move differs, solve its child
too to allow for ties. Count the moves that cost points under perfect
play, including searches that ran out of time before verification.

| Order and history | Limits | 16 empty | 17 empty | 18 empty | Total misses |
|---|---|---:|---:|---:|---:|
| Current | None | 1 | 1 | 3 | 5 |
| Swing, penalize all misses | 4, 8 | 0 | 0 | 1 | 1 |
| Open lines | None | 0 | 2 | 3 | 5 |
| Open lines | 4, 8 | 0 | 0 | 3 | 3 |
| Open lines, 4× weight | 4, 8 | 0 | 0 | 1 | 1 |
| Open lines, 4× weight | 2, 4, 8, 16 | 0 | 2 | 2 | 4 |

Each miss cost one point. On one board with 17 empty squares, playing
`d7` instead of `f1` gave up a win for a draw. Open lines without limits
and the most aggressive pruning both did this. The sample is too small
to separate the other differences reliably.

**Selecting a short list.** When the limit is at most eight, take the
largest key smaller than the preceding key on each request after the
first. The square index makes the keys unique. Compare with sorting
the whole list on the second request. On the [three speed
positions](#2026-12-20--can-minimax-skip-work-without-changing-the-search),
median native node rates changed by +4.1%, +3.9% and −0.7% with limits
4 and 8, and +15.6%, +9.8% and +2.7% with limits 2, 4, 8 and 16
(five one-second searches per position, alternating the order of
the four builds). The development matches used the original sort.

**Choice for the gate.** Match the two leading variants at 100 ms per
move on 200 shuffled `development-v3` openings, seed 2026122023, both
colors. The more aggressive one scored 51.88%
(160–145–95, paired 95% confidence sequence 47.5–56.3%). The direct match
did not settle the difference. Choose open lines with the original
history scale and limits 4 and 8 for the gate. It leaves the deeper
reductions intact, prunes only below the depth where threads put off
one another's moves, and avoided the lost win above. The more aggressive
trial remains worth revisiting separately.

**Stopping.** With fewer replies, another iteration or two could fit
between the search's 256-node checks of the stop signal. A stop requested
in the progress callback after depth 2 let a search complete depth 4.
The search now checks again when that callback returns, for one line
or several. A four-empty-square regression case still gives −41 and
`a1 b1 c1 d1` under both move orders. The timed search now takes 99 nodes
instead of 126 and a fixed-depth search still takes 85.

**Native cost.** Repeat the 144 cold searches at 100 ms with the
optimized selection. Against the speed-only build, mean depth rose
from 10.03 to 11.28 in the openings and from 12.17 to 13.00 in the
middlegames. The candidate finished two plies deeper 28 times, one
deeper 95 times, at the same depth 20 times and one shallower once.
It chose a different move 33 times.

| Mean count per opening | Speed only | Candidate |
|---|---:|---:|
| Positions visited | 684,537 | 598,236 |
| Answered by the table | 250,551 | 191,068 |
| Leaf evaluations | 302,306 | 218,402 |
| Internal nodes expanded | 131,680 | 188,767 |

On the openings the search expands 43% more internal nodes, with more work
to order the moves at each one. It visits fewer leaves and gets fewer cheap
answers from the table. On the same three speed positions, medians
over five alternating one-second rounds on one thread with 64 MiB
gave the following rates and depths.

| Position | v0.24.0 M/s, depth | Speed only | Candidate |
|---|---:|---:|---:|
| `d4 c3` | 7.11, 13 | 7.90, 13 | 6.59, 14 |
| Ten stones | 7.52, 13 | 8.10, 13 | 7.00, 14 |
| Twenty stones | 9.16, 16 | 9.85, 17 | 8.49, 16 |

**Browser speed.** In Chromium 151 compare the candidate with the
released v0.24.0 package. Use one thread, 64 MiB and
nine interleaved rounds on an isolated page. Take the median of fresh
one-second searches on the [standard positions](#2026-12-20--can-minimax-skip-work-without-changing-the-search).
Measure the node rate in a fresh worker each time. In a second test,
warm up the modules, record the time to each depth and, after a reset,
time the same two-million-node request. All fixed results matched.

| Position | Million nodes/s | Depth | Nodes to depth 12 | ms to depth 12 | ms to 2M fixed |
|---|---:|---:|---:|---:|---:|
| `d4 c3` | 4.994 → 4.484 | 12 → 14 | 2,456,768 → 668,901 | 490 → 142 | 370 → 345 |
| Ten stones | 5.026 → 4.683 | 12 → 14 | 2,641,139 → 621,408 | 538 → 129 | 385 → 363 |

The timed search visits 7–10% fewer positions per second. It needs
73–76% fewer positions to finish depth 12. That depth now omits some replies.
The equal-work test still takes 6–7% less time than v0.24.0.

**Correctness.** To compare the optimized selection with the trial,
force the timed policy under a fixed node count in two test binaries.
All 552 searches matched, including the diagnostics. The regular engine
matched the speed-only build in 644 searches with node or depth limits.
These included both net designs, both other evaluators, searches without
a table or without symmetry and continuations within a game. The
WebAssembly smoke and instruction tests passed. Against v0.24.0 the
package matched 66 fixed-depth and error requests and 188 progress
reports, then 192 node-limited searches and 1,360 reports.

All 452 tests passed in both debug and release. Formatting and
clang-tidy passed in debug. The gate binary matched the timed binary
byte for byte. ThreadSanitizer passed. From 16 empty squares, the
exactness stress test played 1,500 games on one thread and 1,500 on
four. It checked 18,362 and 19,170 exact results respectively, played
out 79,464 lines and found no errors.

**Memory.** The ordering table adds 26,208 bytes, shared by all
threads. Force the memory of a WebAssembly engine with a 64 MiB
table down to the nearest working MiB in the heavy request test
(`build/threads/wasm/memheavy.mjs`, short timing setting). With one
thread both packages passed at 68 MiB and failed at 67. With sixteen
threads both passed at 84 MiB and failed at 83. The package allocates
80 and 110 MiB respectively.

**How far behind MCTS?** Play both versions of minimax against the
same MCTS (`mcts12/g000`, 256 MiB, defaults of `000465-75962e7e7096`).
Use 100 shuffled `development-v3` openings in both colors for each
match, seed 2026121967, 7 points, 100 ms per move, one thread, six
workers and 64 MiB for minimax. All 400 games ended normally. The table
shows minimax's scores with paired 95% confidence sequences.

| Minimax | W–L–D | Score | Interval |
|---|---:|---:|---:|
| Speed only | 39–119–42 | 30.00% | 23.7–35.7% |
| Open lines and limits | 50–113–37 | 34.25% | 27.9–39.7% |

Minimax scored better on 27 opening pairs, the same on 60 and worse
on 13. The gain was 4.25 percentage points. Taking the difference
within each opening gives a standard error of 1.81 points and an
approximate 95% paired t interval of +0.65 to +7.85 points. This
short development match suggests a smaller gap. MCTS still leads
comfortably at this time limit.

Local scripts, trial sources, games and timing logs are in
`build/mm-search/`. See `rank.log`, `first.log`, `shape.log`, `endgame.log`,
`finalists.log`, `sorting.log`, `validation.log`, `metrics.log`,
`capacity.log`, `gate.log` and `cross.log`. From the repository root,
`python3 build/mm-search/gap.py` compares the two matches by opening.

## 2026-12-20 — how far does the faster minimax get at 100 ms?

Compare the [two speedups](#2026-12-20--can-minimax-skip-work-without-changing-the-search)
together (`000459-23689ed655cd`) with v0.24.0 (`000458-ef475ce09f8e`).
Both use `run2/g000`, the same search, one thread, 64 MiB, 7 points, and
six workers. In the same cold searches as the ordering study, mean completed
depth rose from 9.81 to 10.01 on 72 `development-v3` openings and from
11.99 to 12.17 on 72 middlegames. Of the 144 positions, 29 finished one
ply deeper, 114 at the same depth and one a ply shallower. Four selected
moves changed.

The faster build scored **52.30%** (420 wins, 374 losses, 206 draws)
in a fixed [comparison](../eval/results.csv) at 100 ms a move. Each side
played both colors on 500 shuffled `development-v3` openings, seed
16318779262471309160.
All games ended normally. The estimate was +32.9 normalized Elo, with a
paired 95% confidence sequence of 49.86–54.78% on the game score. The
runner reported `accept_alt` (log-likelihood ratio 3.707), but this match
had no early stopping and used the development book. Its row is a
comparison and leaves the champion unchanged. The interval includes even
play.

**Holdout gate.** The candidate `000465-75962e7e7096` was byte-for-byte
identical to the speed-only engine in that comparison. Against v0.24.0
at 100 ms it scored **50.925%** (795 wins, 758 losses, 447 draws, paired
95% confidence sequence 49.13–52.73%). Both sides played all 1,000
openings in both colors on `holdout-v3`, seed 4232960474838125973,
with the same net and settings as above. All games finished normally.
The estimate was +13.04 normalized Elo. The log-likelihood ratio of
1.004 stayed between −2.944 and 2.944, so the [gate](../eval/results.csv)
ended at the 2,000-game limit with `continue`. The throughput gain is
measurable. The playing-strength gain remains inconclusive.

**Why did four timed moves change?** Both builds replayed each of the
144 positions at both node counts recorded at 100 ms. In all 288
replays, both builds reproduced the move and depth of the engine that
had searched that many nodes. In each of the four disagreements the faster
build had completed one more ply. For example, both chose `f4` at 547,328
nodes (depth 9) and `b3` at 609,792 nodes (depth 10).

Both builds also played out 48 `development-v3` openings (seed 20261220)
at 200,000 nodes per move, keeping a separate table and history for each
side. All 1,956 decisions matched. In both tests the best move,
score, depth, node count and principal variation agreed exactly. The only
differences were `moveorderevals` and its contribution to `gainqueries`,
which count work done while ordering moves. The local replay and its
results are in `build/mm24/replay_speed.py` and `build/mm24/replay-output.log`.

**Decision.** Keep the two optimizations enabled by default under the
owner's exception for verified speedups that preserve play at fixed
depths and node limits. The gate result stays `continue` and the ledger champion
is unchanged.

**Verification.** On the retained code, `make full-check` passed all
451 tests in each of debug and release, formatting and clang-tidy.
The release binary matched the timed and compared builds byte for byte.
Starting with 16 empty squares, `make exact-stress` played 1,500 games
each on one and four threads. It saw 17,642 and 18,185 exact results
respectively, played out 78,560 lines and found no failures.
`make tsan-check` passed. The WebAssembly rebuild matched the timed
module byte for byte and passed both the smoke and instruction tests.
Against the released package, the Node harness matched another 192
node-limited searches and 1,360 progress reports exactly. These included
resets, continuations, one to three lines, and a node limit with and
without a clock.

**Other browsers.** Compare the same WebAssembly module with the
v0.24.0 package on the two standard openings, one thread and 64 MiB.
Take medians of nine fresh one-second searches on an isolated page.
WebKit and Playwright Firefox alternate builds. Mozilla Firefox runs each
module in a separate session. Playwright's Firefox uses the baseline
compiler only, so keep the figures separate. Rates are millions of
positions per second, release first.

| Browser | `d4 c3` | Ten stones |
|---|---:|---:|
| WebKit 26.5 | 5.114 → 5.519 (+7.9%) | 5.061 → 5.548 (+9.6%) |
| Firefox 153, Mozilla | 5.032 → 5.397 (+7.2%) | 5.038 → 5.401 (+7.2%) |
| Firefox 153, Playwright | 0.823 → 0.867 (+5.4%) | 0.754 → 0.808 (+7.2%) |

Local results in `build/mm24/` are in `depth-speed-dev100.txt`,
`compare-speed.log` and `final-checks.log`.

## 2026-12-20 — do deeper reductions or principal variation search help minimax?

Test each on its own against the speed-only build `000459-23689ed655cd`,
with the original move order. Only timed play changes. Both trials keep
the cached move first, the same cutoff history, and the full search
that must finish before a result is called exact.

- **Deeper reductions.** The [November study](#2026-11-18-which-search-changes-add-strength-at-a-fixed-time)
  left a third ply to try. Starting with move five, reduce by three
  plies where possible (depth four or greater), still by two at depth
  three. Search any move that beats the bound again at full depth.
- **Principal variation search.** After the first move, test each
  alternative against the current best score with a one-unit window
  before searching the whole window. Reopen the window only for a
  result strictly between the bounds. Keep the usual two-ply reduction
  and apply this test to full-depth searches, including retries, when
  the child has at least one ply left. Skip it during exact verification.

Use the same 72 openings and 72 middlegames as the [ordering
study](#2026-12-20--does-blocking-belong-in-minimax-move-ordering)
for cold searches of 100 ms. Depths below are means, baseline first.
Play each trial at 20 ms per move on the same 400 shuffled
`development-v3` openings in both colors (seed 2026122020, 7 points,
`run2/g000`, one thread and 64 MiB each, six workers). All games finished
normally. Intervals are paired 95% confidence sequences.

| Trial | Opening depth | Middlegame depth | W–L–D | Score | Interval |
|---|---:|---:|---:|---:|---:|
| Deeper reductions | 10.06 → 11.03 | 12.15 → 13.32 | 312–319–169 | 49.56% | 46.1–53.1% |
| Principal variation search | 10.03 → 10.04 | 12.18 → 12.15 | 304–324–172 | 48.75% | 45.3–52.1% |

Deeper reductions bought a ply but gave no sign of a better game score.
Principal variation search barely changed depth. Neither justified a
holdout gate or a combination with the ordering change. These are short
development matches. They do not establish a loss at 100 ms. Local sources
and logs are in `build/mm24/` under `third` and `pvs`.

## 2026-12-20 — does blocking belong in minimax move ordering?

The first four moves get a full-depth search. The old order tries a
cached move first, then scores the remaining moves by the mover's gain
times 4,096 plus cutoff history, breaking ties by square index. A square
can also be valuable because playing there denies the opponent a large
gain. The net already ranks squares by this [swing](nets.md). Combining
attack and defense in move ordering also has a precedent in
[Gomoku](https://pp.bme.hu/eecs/article/download/11952/8157/45216).

**Predicting a move.** Use only the 409,176 training records of
`run2/g000`, labeled by `run1/g002` at 5M nodes. Rank legal moves by a
weighted sum of both gains with square index as the tie-break, without
a cached move or history. Count how often the teacher's selected move
appears in the first four. Its search itself used the old order, and
several moves can be equally good.

| Mover to opponent weight | First | First four | Mean rank |
|---|---:|---:|---:|
| 1 to 0 | 24.72% | 51.47% | 7.94 |
| 2 to 1 | 35.63% | 66.35% | 5.54 |
| 4 to 3 | 38.83% | 68.41% | 5.37 |
| 1 to 1 | 39.19% | 68.05% | 5.39 |
| 0 to 1 | 25.57% | 49.86% | 8.14 |

**Development matches.** Keep the cached move and history. Play each
variant against the speed-only build `000459-23689ed655cd` on the same
400 shuffled `development-v3` openings in both colors, seed 2026122020.
Both engines use `run2/g000`, 7 points, one thread, 64 MiB, 20 ms per
move, six workers. All games finished normally. Intervals are paired
95% confidence sequences. The two variants change the balance with
history as well as the ratio of the gains.

| Weights (own, denied) | W–L–D | Score | Interval |
|---|---:|---:|---:|
| 4,096 and 3,072 | 315–318–167 | 49.81% | 46.2–53.4% |
| 2,048 and 2,048 | 341–286–173 | 53.44% | 49.9–57.1% |

The second variant averages the gains so history retains its scale.
Keep the previous order under a node or depth limit, including when
a clock can also stop the search. Only timed play changes.

**What work changed?** Compare the second prototype with the speed-only
build in cold 100 ms searches on six workers. On 72 development openings
it completed 9.96 plies against 10.04. On 72 noisy-search positions at
plies 16–29 from the same minimax training split it completed 12.03 against
12.15. The respective node counts fell by 32,459 and 26,983 per search.
Table cutoffs fell by 28,481 and 28,171. Fresh leaf evaluations fell by
only 3,112 and 628. So a lower node rate here largely reflects fewer
cheap table answers. Local scripts and results are in `build/mm24/`
(`orders.py`, `probe.py` with seed 24122026, and `series.sh`).

**Holdout gate.** Averaging the gains reached **51.35%** (807 wins,
753 losses, 440 draws, paired 95% confidence sequence 49.26–53.44%).
The estimate was +16.57 normalized Elo. The log-likelihood ratio of 2.162
at 2,000 games fell short of 2.944, so the decision was `continue`.
[The gate](../eval/results.csv) compared `000460-b2b68fb0c71c` with
`000459-23689ed655cd` at 100 ms on `holdout-v3`, seed 16936366381091104716,
with the other settings as above. All games finished normally.
Revert this change on its own. The result is encouraging but inconclusive.

With both speedups and this order, the two opening positions
[below](#2026-12-20--can-minimax-skip-work-without-changing-the-search)
ran at 1.055 and 1.115 times the native node rate of v0.24.0 and 1.067 and
1.117 times its rate in Chromium 151. The twenty-stone position ran at
0.985 natively. A repeat over nine alternating one-second searches reached
depth 16 with both builds. The median counts went from 9.210M to 9.162M
nodes, 4.768M to 4.001M table cutoffs and 2.710M to 3.052M fresh leaf
evaluations. The lower node rate came with more work outside the table.

## 2026-12-20 — can minimax skip work without changing the search?

**Yes.** First, skip ordering after a cached move cuts off the node.
Otherwise combine the gain, history and square tie-break in one integer per
move and keep the maximum as the keys are made. Only a request for a second
move sorts them. Second, when no rotation or reflection except the identity
fixes the opponent's stones, no two children can be equivalent. Skip the
child key set there. On Player Two's turn the same condition also fixes
the canonical orientation for every child, since keys compare Player One's
stones first.

Positions per second relative to v0.24.0 (`000458-ef475ce09f8e`). One thread,
64 MiB, `run2/g000`, 7 points, fresh one-second searches. Native figures
are medians over five alternating rounds of all three builds. In Chromium
151 each change was timed against the released package over nine rounds on
an isolated page.

| Position | Native, ordering only | Native, both | Chromium, ordering only | Chromium, both |
|---|---:|---:|---:|---:|
| `d4 c3` | 1.052 | 1.077 | 1.048 | 1.091 |
| Ten stones | 1.057 | 1.094 | 1.065 | 1.090 |
| Twenty stones | 1.056 | 1.083 | — | — |

Ten stones is `a1 g7 d4 b6 f2 c3 e5 d2 d6 b4`. Twenty is
`d4 e5 e4 d5 f4 g4 c5 c4 e3 f2 b3 b6 d2 b2 f3 e6 g5 a1 g1 b4`.

Both builds matched the release in 644 native searches at fixed depths
and node budgets, including continuations, both net designs, the two
other evaluators, and runs without symmetry or without a table. Only
`moveorderevals` and its sum `gainqueries` were excluded from comparison.
The browser packages each matched all 66 fixed-depth and error requests
and 188 progress reports, fresh and after reset, in the Node harness.
Local scripts and results are in `build/mm24/`. These timings measure
throughput. A change to which moves get searched first needs its own match.

## 2026-12-20 — how much did 0.24.0 gain over 0.23.0?

**Native MCTS gained +66.2 normalized Elo.** Its [fixed comparison](../eval/results.csv)
scored 52.45% (779 wins, 681 losses, 540 draws, paired 95% confidence sequence
51.64–53.42%). This includes graph reuse, the penalized root choice, the new
PUCT settings and `mcts12/g000`. The earlier +31.8 estimate used a starting
engine that already had the reuse changes and penalized root choice, and
played on a different book.

Compare `000456-7c933bc62a34` with `000430-947f37aac11a` (0.23.0), using
each build's own defaults, one thread, 256 MiB and reuse, 100 ms per move.
Play 1,000 openings from shuffled `holdout-v3` at 7 points in both colors,
seed 302023771020913211, six workers. All games finished normally. The
candidate won 106 pairs, split 879 and lost 15.

**Speed.** Measure one-second searches from fresh engines on the same
machine at 7 points. The two positions are `d4 c3` and
`a1 g7 d4 b6 f2 c3 e5 d2 d6 b4`. Each cell gives 0.24.0's simulations per
second divided by 0.23.0's for those positions, in order. Use the median
of five alternating rounds natively (256 MiB for MCTS) and nine rounds
per browser (64 MiB, isolated page, separate sessions for the two packages
in Mozilla Firefox).

| Default MCTS | One thread | Four threads |
|---|---:|---:|
| Native | 0.893 / 0.598 | 0.942 / 0.789 |
| Chromium 151 | 0.956 / 0.598 | 0.965 / 0.729 |
| Firefox 153 | 0.905 / 0.615 | — |
| WebKit 26.5 | 0.821 / 0.585 | 0.934 / 0.708 |

The ten-stone position requires more net evaluations per visit with
`mcts12/g000` ([leaf counts](#2026-12-20--how-much-stronger-is-the-complete-v5-candidate)).
The native one-thread ratios with `mcts5/g002` on both sides were
1.081 / 1.012. Across all four environments and both positions, minimax
ran at 0.990 to 1.013 of its former speed and random playouts at 0.994
to 1.001 on one thread. Timings are local to `build/release-0.24.0/`.

**Package.** The built-in net in the 0.24.0 tarball matched all 194
native fixed-visit searches in each of those three browser engines,
including 96 continuations. The minimax comparison against 0.23.0
matched all 66 requests and 188 progress reports under each of four
configurations, both fresh and after reset.

The browser harness must allow timed progress reports even for a fixed
visit count. In Playwright's Firefox, `d4 a1 c4` at 20,000 visits and
5.5 points took long enough for an extra report between visits 2 and
20,000. The extra reports in the plain and isolated checks arrived after
500 and 502 ms, respectively. Each matched a fresh search stopped at
that report's visit count. The final result and continuation matched
the native engine in both cases.

## 2026-12-20 — does mcts12 win on the browser clock?

**Yes in Chromium 151.** At 100 ms per move the candidate beat both the
released 0.23.0 package and the previous net on the new search. The slower
evaluation was included in both matches. Use `mcts12/g000` as the built-in
MCTS net. These games measure the trained net as a whole. The [matched
training tests](#2026-12-19--how-much-of-the-improvement-came-from-the-new-layer)
still give little evidence for the extra layer on its own.

| Opponent | W–L–D | Score | Paired 95% sequence | Normalized Elo |
|---|---:|---:|---:|---:|
| Released 0.23.0 | 142–122–84 | 52.87% | 50.63–55.43% | +73.5 |
| Same search, `mcts9/g000` | 756–709–535 | 51.18% | 50.38–52.04% | +33.8 |

Play both colors on shuffled `holdout-v3` at 7 points, seed 2026122001.
Against 0.23.0 the usual sequential test of 0 against +20 normalized Elo
accepted the alternative after 174 pairs (LLR 2.952, boundary 2.944).
Treat that early estimate cautiously. The second match played a fixed
1,000 pairs, including those 174, and finished at LLR 7.964. The two
estimates share openings and have different opponents.

Use the native runner's `series` with six workers. Each engine process
drives a separate headless Chromium 151.0.7922.34 instance via Playwright.
Call `createEngine({ search: "mcts" })` with the browser defaults of one
thread and 64 MiB. The candidate alone loads the archived net explicitly
(`7885f4e8b277`). Both sides of the second match use the same development
WebAssembly binary with temperature 1.25 and first-play reduction 0.3.
Warm up each engine before the match, reset between games and keep the
graph between moves. Set `searchTimeMs` to 100 for each move. The runner
allows 30 seconds for browser startup. Each call to `analyze` had to
finish within one second. All 2,348 counted games finished normally and
an independent reconstruction of each board agreed with the runner's
scores. Local scripts and transcripts are under `build/release-0.24.0/`
(`match.sh`, `player.mjs`, `audit.py`, `vs-release.out`, `vs-tuned.out`).

## 2026-12-20 — how much stronger is the complete v5 candidate?

The complete candidate gained **+31.8 normalized Elo** against the starting
engine at 100 ms per move on development-v3 at 7 points. Measure the
combination directly because the two winning holdout-v3 gates stopped
early and used different baselines. They estimated +36.9 for the settings
on v4 and +49.7 for changing the net under those settings.

Use the archived `mcts12/g000` on its gate build `000453-e7d50363aef7`
with the new defaults (temperature 1.25, first-play reduction 0.3). The
starting executable `000440-f53165cf88de` matches the code at `2fd86e4`.
It has the graph optimizations, penalized root choice, `mcts9/g000`,
temperature 1 and reduction 0.2. For the net alone use the same gate build
and new defaults on both sides. For the settings alone use that build and
`mcts12/g000` on both sides, specifying both pairs of settings explicitly.

**Fixed length.** Play all 4,022 openings in both colors in the same
shuffled order (seed 2026121968). Each match used 8,044 games, one
thread, 256 MiB, reuse on and six workers. All games finished normally.
Every final score agreed with the reconstructed board. These are
descriptive checks on a book used during development. Each interval is the
runner's paired 95% confidence sequence. The matches share openings.

| Change at 100 ms | W–L–D | Score | Paired 95% sequence | Normalized Elo |
|---|---:|---:|---:|---:|
| Both vs starting engine | 3,000–2,828–2,216 | **51.07%** | 50.66–51.50% | **+31.8** |
| Net alone at new settings | 2,935–2,868–2,241 | 50.42% | 50.02–50.82% | +13.0 |
| Settings alone on v5 | 2,924–2,829–2,291 | 50.59% | 50.31–50.89% | +24.5 |

The combination won 284 opening pairs, split 3,618 and lost 120.
It scored above 50% at all seven opening lengths. For the six lengths
from 4 to 14 plies with 660 pairs each, scores ranged from 50.49% to
51.52%. The net alone was close to even after 12 or 14 opening plies.
Treat the breakdown by length as exploratory. The settings chosen on v4
also helped the new net. Keep them for both residual policies. These
head-to-head estimates have different baselines and do not add up to a
total gain.

**Other time limits.** Compare the complete candidate to the starting
engine on the first 1,000 pairs from that shuffle at three move times.
Reuse the original games for the middle row. The results support a gain
at both shorter and longer times, with too little precision to rank the
size of the gains.

| Time per move | W–L–D | Score | Paired 95% sequence | Normalized Elo |
|---|---:|---:|---:|---:|
| 20 ms | 764–713–523 | 51.28% | 50.40–52.20% | +34.2 |
| 100 ms, same subset | 745–719–536 | 50.65% | 49.88–51.43% | +20.3 |
| 500 ms | 756–721–523 | 50.88% | 50.28–51.57% | +32.5 |

**Native cost.** On the same 24 development-v3 openings as in the
settings test, the median across nine rounds of fresh 100 ms searches
at 7 points on one thread and 256 MiB was 82,555 simulations for the
starting engine, 78,075 for the new search with `mcts9/g000` and 75,232
with `mcts12/g000`. The last is 3.6% below the tuned v4 and 8.9% below
the starting engine. All the timed games above include that cost.

**Browser checks.** Using the archived file explicitly with a local
development package based on 0.23.0, Chromium 151, Firefox 153 and WebKit
26.5 each matched all 194 native searches. Compare move, principal
variation, visits, both depths and win rate to four decimals. This
includes 96 continuations from 4k to 16k and a search to 800k requiring
pruning at 64 MiB. The training workflow authenticated the recorded
winner and previewed the browser entry. No installation was applied.

**Browser cost.** With that package in Chromium 151 on one thread, time
the same 24 openings used natively, with a fresh tree for each search.
Take the median of nine rounds of 100 ms per position, rotating player
order. For the control, add the v5 layer with all 528 parameters zero
to `mcts9/g000`. It reproduced every v4 result at 40,000 visits on all
24 positions at each tree size.

| Visits per 100 ms | Tuned v4 | Zero layer | Trained v5 | v5 vs tuned v4 |
|---|---:|---:|---:|---:|
| 64 MiB | 55,749 | 47,069 | 48,312 | −13.3% |
| 256 MiB | 55,248 | 46,624 | 47,736 | −13.6% |

In nine one-second rounds in Chromium 151 with 64 MiB, tuned v4 reached
1.061 and 0.864 times the throughput of the released 0.23.0 after
`d4 c3` and `a1 g7 d4 b6 f2 c3 e5 d2 d6 b4` respectively. The v5
candidate reached 0.953 and **0.600** times that release's throughput.
The second position is particularly sensitive to the shape of the tree.

On that position, getting to 400,000 visits took 551 ms for tuned v4,
580 ms with the layer zeroed and 808 ms for the trained v5 at 64 MiB.
Count the work natively at that limit. The two trained nets chose e4.
V4 reached 139,426 nonterminal leaves, v5 reached 281,934 and pruned
twice. At 256 MiB neither pruned, yet v5 still reached 262,979 such
leaves and took 823 ms in Chromium vs 554 ms for v4. The extra
evaluation work on this position goes beyond the cost of the layer.
Game results here measure native strength. Browser visit rates alone
cannot establish the change in browser strength.

Local evidence in `build/mcts-v5/` includes `overall.py`, `openings.py`,
`clocks.py`, `transfer.py`, `finalcheck.sh`, `browsersample.sh` and
`sample12.log`. For the next generation, compare against a v4 trained
with the same position weights before adding more work per leaf.

## 2026-12-19 — how much of the improvement came from the new layer?

At 100 ms the two direct tests of v5 against retrained v4 **both scored
49.925%**. Neither provides clear evidence for the layer. Equal weighting
has the stronger case. Keep a matched v4 in future policy experiments.

For each of the two development v5 fits below, train a v4 with exactly
the same nine value tables. This gives both policies the same context.
Match the data, unit weights for both heads, linear policy fit, initial
weights of common layers, batch order and validation rule. Check the
tables, initialization and order by digest and the exports against the
integer reference. Each seed uses its own disjoint samples of shuffled
development-v3 at 7 points. Within a row all three matches play the same
openings both ways, so the comparisons are correlated. These fits are
separate from the exact files in the formal gates.

| Seed | Budget | Pairs per match | v5 vs matched v4 | Paired 95% sequence | v4 vs installed | v5 vs installed |
|---:|---|---:|---:|---:|---:|---:|
| 0 | 16k visits | 800 | 51.31% | 50.38–52.33% | 50.88% | 51.91% |
| 1 | 16k visits | 800 | 49.50% | 48.46–50.51% | 51.81% | 51.09% |
| 0 | 100 ms | 1,000 | 49.925% | 49.33–50.54% | 50.55% | 50.575% |
| 1 | 100 ms | 1,000 | 49.925% | 49.29–50.53% | 50.45% | 50.625% |

The direct timed matches went 717–720–563 and 739–742–519. All players,
including the installed `mcts9/g000`, used the same executable and the new
search settings (temperature 1.25, first-play reduction 0.3, c = 1).
One thread, 256 MiB, total root visits including reuse, six match workers.
Changing both seed and sample limits what we can say about the difference
between the two 16k results. See `build/mcts-v5/matched.py` and
`matched-training.json`.

## 2026-12-19 — can v5 win with one vote per position in both heads?

**Yes.** [`mcts12/g000`](../training/minimax/recipes/mcts12.toml), net
[`7885f4e8b277`](../models/candidate-sha256-7885f4e8b2772036b12bd18cf34b5cfbe9f5d1f1e85d28acd989d3945be9a17d.poe2net),
won its gate against `mcts9/g000`. The built-in net is still `mcts9/g000`.

**Training.** Repeat the 60,000 games of `mcts10` and `mcts11` with the
same teacher, `mcts9/g000`, and 4,000 simulations. All three feature files
matched byte for byte (686,797,664 bytes). Use the same equal-weight linear
policy as `mcts11`. This time refit the value too, giving each of the
1,259,847 distinct training positions one vote. Keep the accumulated targets,
occurrence-weighted input scaling and validation, and a 50% root value blend.
Fit the policy residual using the new value features. The refit on the
RX 6800 XT chose value epoch 36 and policy epoch 10. Its quantized weights
differ from the development fit at the same seed. No weights clipped.
The rule, integer and symmetry checks each covered 2,048 positions.

**Gate.** Both sides used build `000453-e7d50363aef7`, c = 1, temperature
1.25 and first-play reduction 0.3. Play shuffled holdout-v3 at 7 points,
100 ms per move, one thread, 256 MiB with reuse, six match workers. Score
**51.60%** (193–177–130 in 500 games, paired 95% confidence sequence
50.03–53.27%, **+49.7 normalized Elo**). Of 250 opening pairs, 224 broke
even, 21 went win–draw and five went loss–draw. The sequential test of 0
against +20 accepted the alternative (LLR 3.046, boundary 2.944). An early
stop makes the size of the gain uncertain. This measures the whole trained
net with the new search settings held constant. Against minimax with
`run2/g000` at 100 ms on shuffled development-v3 at 7 points the score was
72% (57–13–30 in 100 games, 63.14–79.60%).

## 2026-12-19 — does equal weighting help the value too?

It recovered the loss from fitting a new value by count at fixed visits.
At 100 ms the extra gain over freezing the old value was small.

**Value alone.** Train three values on the same `mcts10/g000` data, giving
a merged training row weight equal to its occurrence count, the square
root of the count, or one. Use the same starting parameters and batch
orders (checked by digest), occurrence-weighted feature scaling, 50% root
value targets, AdamW at 0.003 with decay 0.03 and the best validation loss
in 40 epochs. Use fresh fits in all arms. The count fit had validation loss
0.25160 against the blended target before quantization, close to the archived
fit's 0.25152, but produced different tables.

Keep the installed policy and its own hidden inputs throughout. Replace only
the value passed back through the search. Check both identity substitutions
against ordinary search on 256 fixed-visit traces, and each quantized net
against the integer reference on 2,048 validation positions. The following
games used the same 800 opening pairs on shuffled development-v3 at 7 points,
16,000 total root visits including reuse, 256 MiB, one thread, temperature
1.25, first-play reduction 0.3, c = 1. The two loss columns score native
integer predictions against game outcomes on the same validation split,
weighting respectively by occurrences and by distinct positions.

| Value | By occurrence | By position | Score vs installed value | Paired 95% sequence |
|---|---:|---:|---:|---:|
| Installed | 0.24309 | 0.13589 | — | — |
| Count | 0.22843 | 0.13520 | 48.69% | 47.46–49.87% |
| Square root | 0.22710 | 0.12899 | 49.97% | 48.84–51.10% |
| One | 0.23005 | 0.12754 | 50.81% | 49.75–51.95% |

Against the count fit, square root scored 51.13% (50.13–52.18%) and equal
weights scored **52.03%** (51.04–53.14%). Behind the policy-only v5 with
its context still frozen, the last value scored 50.16% (49.05–51.25%)
against the old value. The crossed heads need a second evaluation per leaf.

**Ordinary v5.** Now train a policy in each value's own context using the
same equal-weight linear fit, starting residual parameters, training order
and validation rule as the policy-only v5. The engine evaluates each leaf
once. Play all fixed-visit games on the same 800 pairs. For the timed games
exclude those pairs and the 2,000 pairs from the earlier timed policy trials.
Play both matches on 1,000 more pairs with seed 2026121964.

| Equal weights in both heads against | Limit | Games | Score | Paired 95% sequence |
|---|---:|---:|---:|---:|
| Count-weighted value | 16k | 1,600 | 52.38% | 51.22–53.59% |
| Square-root-weighted value | 16k | 1,600 | 50.94% | 50.00–52.00% |
| Frozen value | 16k | 1,600 | 50.88% | 49.69–52.10% |
| Installed `mcts9/g000` | 16k | 1,600 | 51.91% | 50.75–53.13% |
| Frozen value | 100 ms | 2,000 | 50.13% | 49.46–50.80% |
| Installed `mcts9/g000` | 100 ms | 2,000 | 50.58% | 49.86–51.36% |

The first fit cleared the thresholds for a repeat (above 50% against the
count value at 16k and the frozen value at 100 ms, at least 50.4% against
installed at 100 ms). Change both training seeds from 0 to 1. Against
installed, the second fit scored 51.09% (49.86–52.36%) at 16k on 800 pairs
and 50.625% (49.96–51.36%, 747–722–531) at 100 ms on another 1,000.
The four samples within this two-head test are disjoint, though the
development book was used for other tests too. Both seeds scored above
even at both budgets. Keep seed 0 for the [mcts12 gate](../training/minimax/recipes/mcts12.toml).
This measures a new fit against the installed player. The two timed results
by themselves leave substantial uncertainty about the size of the gain.
See `valuefit.py`, `valuegames.py`, `jointfit.py`, `jointgames.py` and
`confirmjoint.py` in `build/mcts-v5/`.

## 2026-12-19 — can v5 win with the previous value and one policy vote per position?

The [mcts11 recipe](../training/minimax/recipes/mcts11.toml) reached the
2,000-game cap without a decision. **Keep `mcts9/g000`**. The result is
encouraging for the weighting change but cannot establish an advantage for
the new layer on its own.

Use the same teacher, seed and 60,000-game settings as `mcts10/g000`. The
686,797,664 bytes of features matched exactly. The policy gets one vote per
merged training position as in the development test below. The nine value
tables, including the context used for the policy, match `mcts9/g000` exactly.
On the RX 6800 XT the policy refit again selected epoch 7 but did not reproduce
the development model bit for bit. Validation cross-entropy after quantization
was 1.08263 vs 1.08215. No parameters clipped. Candidate `eaed0a8a69d0` passed
the rule, integer and symmetry checks on 2,048 positions.

On build `000451-329ede088191`, set temperature 1.25, first-play reduction
0.3 and c = 1 explicitly for both players. Shuffled holdout-v3 at 7 points,
100 ms per move, one thread, six workers. Score **50.525%** (729–708–563,
+18.2 normalized Elo, paired 95% sequence 49.9–51.2%). Of 1,000 opening
pairs, 51 went win–draw, 30 went loss–draw and 919 broke even. The
sequential test of 0 against +20 ended at LLR 2.725, short of 2.944
(`continue`). Against minimax with `run2/g000` on shuffled development-v3
at 7 points and 100 ms the score was 68% (61–25–14, 59.0–77.2%). Local
checks in `build/mcts-v5/` include `formal11.log` and `mcts11-check.json`.

**Inference cost.** Eleven native variants tried sharing line lookups
between the linear policy and residual, AVX-512BW across the 32 units,
integer dot products in the policy context and 16-bit squaring in the
extra eight units. Each reproduced all move indices, prior bits and values
on 4,096 validation boards at three temperatures with four nets including
extreme weights. Twelve rotations on this machine gave 678 ns per leaf
with priors for `mcts9/g000` and 776 ns for `mcts11/g000`. Even taking the
fastest median for each, the results were 672 and 768 ns. Leave the code
as it is. See `build/mcts-v5/variants.py`, `leafbench.py` and
`fastleaf/timing.json`.

## 2026-12-19 — how much should a repeated position count for policy?

Give each merged training row one vote. In the training split of `mcts10/g000`,
1,115,651 of 1,259,847 distinct board and handicap keys occurred only once.
The most common 1% accounted for **504,970 of 2,051,868** occurrences (24.61%).
For each design, fit the policy twice on the same rows, with the number of
occurrences as the weight or with equal weights. Keep all visits in the target,
including those from repeats. Freeze the nine value tables and hence the
context from `mcts9/g000`. Train the linear policy at L2 1e-6 for up to 500
iterations and the residual for ten epochs with the same batch orders, seed 0.
Select epochs by occurrence-weighted validation cross-entropy.

Weighting each key once reduced that loss after quantization from 1.11595 to
1.09295 for v4 and from 1.10836 to 1.08215 for v5. On the 13,723 contested
validation keys in the calibration test below, agreement with the leading
move of the clean 64,000-visit search rose from 6,951 to 7,173 for v4 and
6,841 to 7,113 for v5.

**Games.** Shuffled development-v3, 7 points, both colors, one thread,
256 MiB, reuse on. Give both sides temperature 1.25, first-play reduction
0.3, c = 1 and penalized root choice. The visit limit includes inherited
visits. Each cell gives the score of the equal-weight policy and the paired
95% confidence sequence.

| Opponent and budget | Pairs | v4 | v5 |
|---|---:|---:|---:|
| Same design trained by count, 16k visits | 800 | 52.38% (51.29–53.61) | 52.22% (51.05–53.56) |
| Installed, 16k visits | 800 | 50.81% (49.66–51.95) | 51.44% (50.37–52.57) |
| Same design trained by count, 100 ms | 1,000 | 50.68% (50.01–51.44) | 50.80% (50.17–51.51) |
| Installed, 100 ms, first sample | 1,000 | 50.23% (49.62–50.85) | 50.55% (49.90–51.22) |
| Installed, 100 ms, repeat | 1,000 | 50.35% (49.71–51.01) | 50.38% (49.69–51.10) |
| Installed, 100 ms, pooled | 2,000 | 50.29% (49.84–50.75) | 50.46% (49.98–50.96) |

On the same 800 pairs, v5 against v4 with equal weights scored 50.28%
(49.25–51.31%). The gains over count weighting persisted with the old search
settings (51.78% for v4, 53.19% for v5) and with separate multipliers fitted
on validation (0.74 vs 0.73 for v4, 0.72 vs 0.68 for v5, reduction 0.3 for
all four, scores 52.06% and 51.84%). These are correlated checks.

The timed samples excluded the 800 earlier pairs and each other. Reverse
the order of the designs in the repeat. Before that repeat, require a win
over the count control and a score above 50% against installed in each
sample. Among qualifiers choose the higher pooled score against installed,
favoring v4 within 0.10 percentage points for its lower evaluation cost.
Both qualified. V5 led by 0.175 percentage points and goes to the gate.
Its 1,466–1,429–1,105 (+16.2 normalized Elo) still leaves 50% inside the
paired confidence sequence. This selection does not establish a gain for the layer.
See `build/mcts-v5/protocol.md`, `unitfit.py`, `unitgames.py`, `unitadjust.py`,
`singleclock.py` and `unitrepeat.py`.

## 2026-12-19 — how should PUCT explore with a sharper policy?

Use a policy temperature of **1.25** and a first-play reduction of **0.3** with
the residual policies (v4 and v5). Keep c = 1, the penalized final choice, and
the original net. Dividing logits by 1.25 makes less likely moves easier to
explore. The larger reduction makes the search more selective about when
to try a new move. Leave the linear policies and training self-play alone.

**Gate.** Use the same release executable `000448-687684399eaf` and built-in
`mcts9/g000` on both sides. Set both options explicitly against 1 and 0.2.
On shuffled holdout-v3 at 7 points, 100 ms a move, one thread, 256 MiB, six
workers, the new settings scored **51.14%** (244–229–185, 658 games, **+36.9**
normalized Elo). Of the 329 pairs, 1 was won twice, 20 went win–draw, 301
broke even, 7 went loss–draw and none was lost twice. The sequential test of
0 against +20 accepted the alternative (LLR 3.055, boundary 2.944). The
separate paired 95% score confidence sequence still includes 50% (49.88–52.59%).
Against minimax with `run2/g000` on shuffled development-v3 at 7 points and
100 ms the score was 71% in 100 games (64–22–14, 61.53–80.31%).

**Selection on development-v3.** Same handicap, one thread, reuse on, shuffled
openings played in both colors. Limits in visits include reused root visits.
Screen 12 settings for c, reduction and multipliers on the policy and value
logits with `mcts9/g000`. At 4,000 visits (400 pairs) softening the policy with
c = 0.7 scored 52.19%, but on 800 new pairs at 16,000 visits it scored 49.97%.
Softening it with reduction 0.3 scored 51.44% then 50.44%. Choose only that
combination for timed confirmation. Exclude both screens and integration games.

| Change at 100 ms | Opening pairs | Score | Paired 95% sequence |
|---|---:|---:|---:|
| Both settings, first sample | 1,000 | 50.90% | 50.30–51.61% |
| Both settings, new sample | 1,000 | 50.88% | 50.29–51.58% |
| Temperature only, same new sample | 1,000 | 50.28% | 49.60–51.00% |
| Reduction only, same new sample | 1,000 | 50.10% | 49.40–50.77% |

The two disjoint samples together scored **50.89%** (1,465–1,394–1,141,
50.46–51.38%, +32.7 normalized Elo). The components alone were less convincing.
Shorter checks of both settings gave 51.75% with 64 MiB (400 games), 50.50%
on four threads (300 games), and 51.75% at 500 ms (200 games). Each interval
includes 50%. With `mcts2/g000` on both sides, the new settings scored only **28.92%**
at 16,000 visits (600 games) and **37.63%** at 100 ms (400 games). In the
400-game timed tests with `mcts4/g000`, `mcts5/g002` and `mcts10/g000` the
change scored 50.25%, 49.75% and 50.50%. Only the installed v4 has a gate.

**Cost.** On 24 fresh development-v3 positions at 7 points, the median over
eight rounds was 82,264 simulations per 100 ms before the CLI change, 82,380
with the old settings and 78,984 with both new ones. At 80,000 visits the new
search reached more distinct nodes (73,841 vs 71,655) and averaged 21.40 plies
vs 23.01. On the same 4,096 validation positions, evaluating the net and
computing priors took 673.6 vs 671.7 ns (ten rounds). The cost in visits thus
comes with a change in where the search spends them. The timed games include it.
Local records in `build/mcts-v5/` include `protocol.md`, `combined.json`,
`settingstime.json`, `geometry.json` and `searchgate.sh`.

**Adoption.** Compare the new defaults with the gate executable given the
respective settings above. For each of `mcts2/g000`, `mcts4/g000`, `mcts5/g002`,
`mcts9/g000` and `mcts10/g000`, search 64 development-v3 openings at 7 points
to 4,000 visits, then continue to 16,000, once each at 1 and 256 MiB. All
1,280 searches agreed. Replaying the first 2,000 games each of `mcts9/g000`
and `mcts10/g000` reproduced all 172,672 self-play records. Only the build
identity and dirty flag differed. Minimax in the local WebAssembly package
matched 0.23.0 on 66 requests and 188 progress reports. The package passed
checks with and without isolation in Chromium 151, Firefox 153 and WebKit 26.5.

**Browser cost.** In Chromium 151 with 64 MiB, median over nine one-second
rounds, throughput relative to 0.23.0 was 1.014 and 1.004 for minimax and
1.058 and **0.863** for MCTS, respectively on `d4 c3` and
`a1 g7 d4 b6 f2 c3 e5 d2 d6 b4`. The latter loss follows the new settings.
Use a single WebAssembly build that can switch between them. Verify 32
searches from 20,000 to 800,000 visits against the corresponding packages.
In seven one-second rounds on the ten-stone position the switch took
throughput from 0.79 to 0.67 million visits/s at both 64 and 256 MiB. The
old settings were within 0.4% of the build before the temperature option.
On `d4 c3` the same switch cost about 1%.

Count the work natively at 800,000 visits on the ten-stone position. With
64 MiB the two searches reached 203,412 and 314,153 nonterminal leaves,
respectively, evaluating 2.02 and 3.22 million legal moves. More visits
needed the net instead of a terminal score. Prunings rose from one to two.
Even at 256 MiB with no pruning, nonterminal leaves rose from 183,776 to
240,407. Both searches chose e4. See `build/mcts-v5/attribution/counts.txt`,
`attribute.log` and `browsercost.log`.

## 2026-12-19 — do better replies deserve more weight in the search?

Keep the graph's original backup and exploration formula. Two ideas looked
promising at fixed visits and lost the advantage at fixed time. These probes
preceded the temperature change. All used `mcts9/g000` on shuffled development-v3
at 7 points, reuse on, one thread, 256 MiB. Screen at 4,000 total root visits
on 500 pairs, check leaders at 16,000 on 1,000 new pairs, and time one from
each family at 100 ms on another 1,000 pairs.

- Of 21 selection variants, gradually increasing the exploration bonus by
  multiplying it by `1 − 128 / (256 + parent visits)` scored 50.75% at both
  visit limits. At 100 ms it scored 50.08% (49.42–50.75%).
- Of ten variants of backup, the most promising estimated an internal node
  for the player to move as the higher of its mean and the best reply's
  `Q − 1 / sqrt(visits)`. Use this estimate on incoming edges, including when
  refreshing shared children. It scored 51.05% at 16,000 (50.33–51.85%, +32.9
  normalized Elo). Even the faster version managed 69,873 simulations per
  100 ms on the positions above, about 15% below the control. In timed games it
  scored 49.70% (49.08–50.27%). See `choice.py`, `replycopy.py`, `fastreply.py`,
  `ramptime-low.json` and `replyclock-q1.json` in `build/mcts-v5/`.

## 2026-12-19 — did v5 lose because of the teacher or the policy?

Both changes made the policy more confident on contested positions. Calibrating
the priors separately for each fit largely closed the gap in games. We still
found no advantage for the new layer over the incumbent.

Train four policies, crossing v4 and v5 with the games behind `mcts9/g000`
(earlier, taught by `mcts5/g002`) and `mcts10/g000` (newer, taught by
`mcts9/g000`). Each source has 60,000 games, the same self-play settings
and seed 1. Replaying the first and last 2,000 earlier games with the newer
tool reproduced every move record. Freeze the installed value and policy
context, which had trained on the earlier source. Use one linear fit per
source (L2 1e-6, 500 iterations), the same initial residual layers and batch
orders, seed 0, best of ten epochs on each source's validation split.

For the 13,723 contested validation keys below, compare the prior on the
model's favorite with the visit share that move got in a clean 64,000-visit
search of the installed net. Give each key one vote. Find the multiplier on
policy logits that minimizes cross-entropy against those visit shares and
round to two decimals. The installed model itself gave its favorite 52.15%
against 43.66% of visits and fit a multiplier of 0.82. This measures agreement
with one search, which can itself prefer the wrong move.

| Data | Policy | Mean top prior | Visit share | Same leader | Multiplier |
|---|---|---:|---:|---:|---:|
| Earlier | v4 | 52.18% | 43.40% | 7,137 | 0.81 |
| Earlier | v5 | 54.54% | 43.09% | 6,966 | 0.76 |
| Newer | v4 | 55.06% | 42.88% | 6,951 | 0.73 |
| Newer | v5 | 57.37% | 42.60% | 6,841 | 0.68 |

Use the same 800 opening pairs as the head substitutions below. Each comparison
uses shuffled development-v3, 7 points, 16,000 total root visits including
reuse, one thread, 256 MiB, c = 1 and first-play reduction 0.2. Each calibrated
side uses its own multiplier. The intervals are paired 95% confidence sequences.

| Challenger vs control | Original priors | Calibrated priors |
|---|---:|---:|
| v5 vs v4, earlier data | 49.22% (47.98–50.40) | 50.13% (49.06–51.23) |
| v5 vs v4, newer data | 48.88% (47.59–50.09) | 50.38% (49.19–51.60) |
| Newer vs earlier, v4 | 48.38% (46.95–49.70) | 49.06% (47.90–50.15) |
| Newer vs earlier, v5 | 48.66% (47.18–50.09) | 49.84% (48.65–51.08) |
| Earlier v5 vs installed | 49.41% (48.10–50.65) | 49.97% (48.84–51.10) |
| Newer v5 vs installed | 47.56% (46.03–48.97) | 49.81% (48.65–50.97) |

The earlier v4 refit scored 50.34% against installed (49.41–51.36%). On the
newer v5 fit alone, 0.68 scored **52.19%** against 1 (613–543–444, 50.84–53.68%).
These comparisons are correlated. The frozen-value fits differ from the
official candidate, which also learned a new value. See `build/mcts-v5/`,
especially `teacherfit.py`, `teachers.py`, `confidence.py` and `adjusted.py`.

**Diversity.** At plies 12–35 the two training splits had almost the same
number of contested occurrences (94,099 and 92,257), but 43,176 and 30,100
distinct contested board and handicap keys. Another 60,000 games from the
newer teacher with seed 3 (`mcts9/g002`) gave 29,884. Count a position as
contested when its mean root value is in [0.15, 0.85] and its leading move
has less than 90% of visits.

Try changing only the starts or move sampling of `mcts10` (`pilots.py`).
In 2,000 games the control gave 2,180 such keys. Raising the temperature of
the opening policy from 1.4 to 1.8, 2.2 or 2.8 gave 2,163, 2,016 and 1,847.
A noisy 200-visit start search at temperature 2 gave 1,653. Drawing moves
at temperature 1 to ply 16 gave 2,080. Transferring 37.5 percentage points
of starts from the policy to minimax gave 2,300. The latter also improved
coverage over 12,000 games at seed 2026121953, from 8,710 to 9,352 (+7.4%).
That increase in coverage alone says little about playing strength.

## 2026-12-19 — can a student learn the penalized final choice?

No measurable gain in play. Keep visit targets in self-play. This test used the
original training and validation records of `mcts9/g000` and `g002` with the value
frozen as in the line-layer experiment below.

- For positions with mean root value in [0.15, 0.85] and under 90% of visits on
  the leader, replay the earlier 4,000- and 16,000-visit teacher searches. All
  175,708 draws across 123,379 board and handicap keys matched the original counts.
  Exchange the pruned counts of the leader and the penalized choice on each draw.
  Recombine draws as before. This preserves each draw's total and entropy.
- At 4,000 visits, 1,663 of the 13,723 validation keys changed leader. Agreement
  with the penalized move of an independent 64,000-visit search without exploration
  noise rose from 9,424 to 9,950. Agreement with its visit leader fell from 10,257
  to 9,694. Solve all 762 changes with at most 18 empties at the position's own
  handicap. The exchange improved the perfect-play outcome 29 times and hurt
  six times. At 16,000 visits, 12 improved and one worsened in 732 late changes.
  This is a sample selected for disagreement.
- Fit two `mcts-v4` policies with seed 0 and the same batches. Change only the
  triggered training labels at 4,000 visits. This altered 15,739 training rows
  representing 62,707 occurrences. Both fits selected on the original replay
  targets. The control fit differed from the old archived probe, so both students
  were trained afresh. Hits on the deep penalized move fell from 5,792 to 5,750.
- On shuffled development-v3 at 7 points, the exchange scored 49.65% at 4,000
  visits without reuse (705–719–576, paired 95% sequence 48.46–50.85%) and
  50.15% at 100 ms with reuse (730–724–546, 49.51–50.83%). Both ran 2,000 games,
  one thread, 256 MiB, six workers. See `build/mcts-v5/targets.sh` for the fits
  and series and `deep.json` and `endings.json` there for teacher checks.

## 2026-12-19 — how did the full v5 generation play?

Keep `mcts9/g000`. The [mcts10 recipe](../training/minimax/recipes/mcts10.toml)
reused the incumbent generation's 60,000-game settings with `mcts9/g000` as the
new teacher. Its 2,580,743 move records yielded 1,575,224 positions, including
1,259,847 for training. Fit both heads anew. The residual selected epoch 9 and
the export clipped no weights. The candidate checks passed on 2,048 positions.

On shuffled holdout-v3 at 7 points, 100 ms and one thread, `mcts10/g000`
(`2a306cd62bf0`) scored 48.9% against `mcts9/g000` on build `084d083`
(145–155–144, −29.3 normalized Elo). The 0 against +20 test reached
`accept_null` in 444 games (LLR −2.945, boundary −2.944). The separate paired
95% confidence sequence was 46.6–50.8%. The chain stopped. Against minimax
on the same build, shuffled development-v3 at 7 points and 100 ms, the candidate
scored 67.5% in 100 games (56–21–23, 58.9–75.9%, seed 2026121930).

**Which head?** Use each network's own hidden features to compute its policy.
Substitute only the final value going back through search. Check 256 fixed-limit
searches for each unmodified combination against the regular executable, including
reuse. Mixing requires an extra evaluation. Set a limit of 16,000 root visits
including reuse on the same 800 development-v3 opening pairs, 7 points, one thread,
256 MiB (seed 2026121931).

| Change from incumbent to candidate | Other head | Score | Paired 95% sequence |
|---|---|---:|---:|
| Both | — | 47.72% | 46.19–49.16% |
| Policy | Incumbent value | 48.28% | 46.79–49.66% |
| Policy | Candidate value | 48.28% | 46.87–49.59% |
| Value | Incumbent policy | 48.94% | 47.68–50.16% |
| Value | Candidate policy | 48.84% | 47.48–50.15% |

The candidate policy lost ground with either value. The value estimates were
also lower, with more uncertainty. These five correlated comparisons
(`build/mcts-v5/heads.sh`) still include the change of teacher and data. See
the matched policy comparison below for the architectural effect.

## 2026-12-19 — does a move benefit from the other empty squares on its lines?

At 100 ms we could not distinguish either extra policy layer from the matched `mcts-v4`.
The [line layer](mcts.md#mcts-v5) gained a little at 4,000 simulations. Most of its
improvement in average policy loss also appeared with a second layer that sees only the
move itself.

**Control.** Fit one linear policy on the original 4,000-visit training splits of
`mcts9/g000` and `g002`, with 2,762,939 rows and the ordinary occurrence weights.
Freeze all nine integer value tables from the installed `mcts9/g000`. Use the same
starting policy, common layer initialization and batch orders for three fits. Use
seed 0 for the residual, ten epochs and best validation loss. The local layer adds
544 parameters and the line layer 528. One weight clipped on the local export.

| Policy | Loss | Fresh top move | 16k leaders | Changed leaders | ns/evaluation | Simulations in 100 ms |
|---|---:|---:|---:|---:|---:|---:|
| Matched v4 | 1.16586 | 81.89% | 6,731 | 672 | 433 | 79,000 |
| v4 + 16 local units | 1.15763 | 82.52% | 6,655 | 653 | 519 | 76,280 |
| v5, 8 units with line context | 1.15552 | 82.39% | 6,742 | 662 | 531 | 74,683 |

Loss is the native integer policy's cross-entropy over 345,869 validation records,
weighted by occurrences. Fresh top moves are on 45,091 `g001` validation positions
whose board and handicap are absent from both source corpora. The last two quality
columns count matches with the leader after replaying the 16,000-visit targets on
13,723 distinct contested positions, then the 2,226 where the 4,000- and 16,000-visit
leaders differ. Each board and handicap counts once there. On the fresh contested
subset the three policies got 661, 661 and 657 of 1,362 first choices right.

**Cost.** Six rotations of native release builds on this machine, one thread. The
timings are medians over repeats of 4,096 validation positions for inference and
20 fresh development-v3 openings at 7 points for search (256 MiB). With the new
layer's weights zero, searches agreed with the installed policy at 16,000 visits
and ran at 0.939× its 100 ms throughput. The two trained policies grow different
graphs.

**Browser cost.** In Chromium 151 the first, scalar WebAssembly projection ran
at 0.37× and 0.63× matched v4's speed after `d4 c3` and after ten stones. Packing
the weights in pairs for `i32x4.dot_i16x8` raised those ratios to **0.83× and
0.88×**. With a zero correction on the installed v4, isolating the additional
cost at equal predictions, the ratios were 0.90× and 0.97×. These were local
development packages based on 0.23.0, one thread, 64 MiB, medians of five
800 ms searches for the scalar version and nine for SIMD. The two builds agreed
on all results and progress reports for 576 searches to 4,000 simulations across
three nets, including the native reference fixture. Default minimax matched
0.23.0 on 66 requests and 188 progress reports.

**Games.** Each row is a fixed 2,000 games against matched v4 on shuffled
development-v3 at 7 points, six workers and one thread each, 256 MiB, penalized
root choice. Play each opening both ways. Use the same openings for both
challengers at a given limit, disabling reuse at 4,000 visits and enabling it at
100 ms. The intervals are paired 95% confidence sequences.

| Challenger | Limit | W–L–D | Score | Interval | Normalized Elo |
|---|---|---:|---:|---:|---:|
| Local | 4,000 visits | 699–687–614 | 50.300% | 49.03–51.55% | +5.9 |
| Lines | 4,000 visits | 722–682–596 | 51.000% | 49.72–52.32% | +19.0 |
| Local | 100 ms | 706–705–589 | 50.025% | 49.26–50.79% | +0.8 |
| Lines | 100 ms | 715–708–577 | 50.175% | 49.43–50.94% | +5.5 |

The transcripts and independent final-board checks are in `build/mcts-v5/`
(`screen.sh`, seeds 2026121910 and 2026121911). These are development comparisons
with one training seed. A generation trained by `mcts10.toml` also gets a new
value fit, new games and the installed net as teacher and opponent.

## 2026-12-19 — should PUCT always play the most visited move?

A move can keep its lead in visits after the search has turned to another move. After
development-v3 line 1446 and `d4 b6`, the search with reuse gave `b5` 14,101 visits and
a mean of 0.583 after 8,000 new simulations. All of the next 8,000 went to `e3`, which
reached 10,931 visits and a mean of 0.709. By 64,000 new simulations `e3` led in visits.

We kept `mcts9/g000`, graph reuse and PUCT selection fixed. For the [final choice](mcts.md#puct)
we tried the mover's mean result minus `1 / sqrt(move visits)`. This lets a move with a
higher estimate overtake the leader while discounting estimates from very few visits.
The penalty is a heuristic. Repeated visits through a graph are correlated.

On development-v3 at 7 points the prototype scored 51.92% at 4,000 new simulations
(1,200 games), 51.63% at 16,000 (2,000 games) and 51.31% at 100 ms (996 games) against
playing the visit leader. The implementation reproduced all 64,210 choices in the two
fixed-work matches, including 3,843 changes from the visit leader. Training self-play
still uses visits. In 64 self-play games with and without exploration, all 1,893 records
matched byte for byte.

In Chromium 151 the development package reached 1.083× the throughput of 0.23.0 after
`d4 c3` and 1.010× after ten stones (one thread, 64 MiB, median of nine one-second
searches). This comparison includes the earlier graph speedups.

**Gate.** We kept the rule without an extra threshold. On shuffled holdout-v3 at 7 points,
100 ms per move and one thread each, `f53165c` scored 51.009% against `fb0c3cb`
(233–220–191 in 644 games). Of 322 openings played both ways, it finished half a point
ahead on 16, even on 303 and half a point behind on 3. The test of 0 against +20
normalized Elo crossed its upper boundary (2.972 against 2.944, `accept_alt`, estimate
+41.4). The separate paired 95% confidence sequence of 49.900–52.205% still included
50%. Against the same build's minimax at 100 ms on shuffled development-v3 at 7 points
(seed 231226), it scored 77% (67–13–20 in 100 games, 66.9–85.6%).

**Endgame risk.** We solved the choices that differed from the visit leader with at most
18 empty squares in the development matches. At 100 ms four of 677 improved the outcome
under perfect play and none worsened it. At 16,000 new simulations two of 1,191 turned
draws into losses and none improved. Both games actually drew. To reproduce the two
positions, start with the indicated line of [development-v3](../eval/openings/development-v3.txt)
at 7 points, then play the moves given. Player 1 was choosing with graph reuse.

- Line 2745, then `d5 f2 b6 b2 f6 e4 e6 b3 d6 c6 f5 f3 b4 c2 f1 a6 d2 f7 a1 g1 d1 d7`.
  The visit leader `c1` draws. The chosen move `c7` loses.
- Line 3586, then `d6 c4 b6 e2 f1 d4 d2 e4 f5 f4 b4 c3 c5 e3 f3 b2 b3 g4 e7 f2`.
  The visit leader `d5` draws. The chosen move `c1` loses.

## 2026-12-18 — can shorter PUCT move lists preserve the search when memory fills?

Yes. On one thread, `9c836db` stores four moves at first for most non-root positions,
charging for every legal move ([Memory](mcts.md#memory)). This keeps the pruning schedule
of `576660c`. On the eight 64 MiB development-v3 lines at 7 points where the earlier
prototype changed three best moves, the final build `fb0c3cb` matched all 176 results
and all 12 prunings.

We compared the release libraries at `fb0c3cb` and `576660c` with `mcts9/g000`, alternating
order on one core. On two more sets of eight development-v3 lines at 7 points, plies 10–31,
we added 54,000 simulations per turn, timing from the change of root. All 16 lines got
faster. At 64 MiB throughput rose 6.7% and mean occupied arena space fell from 25.74 to
15.14 MiB. At 256 MiB neither build pruned, throughput rose 8.7% and occupied space fell
from 39.14 to 22.97 MiB. Both figures exclude the table. We left the allocation unchanged.
Advancing the root accounted for about 30% of the time saved. With heavier pruning on
other lines, 15,000 new simulations at 1 MiB and 30,000 at 8 MiB gained 2.45% and 2.08%.

Across the native replays, 1,310 ordinary searches and 1,310 probes of the reused graph
agreed field for field, including 3,000 prunings in 51,786,000 simulations per build. The
executables gave identical output on 504 searches. A separate audit matched path checksums
over 9,313,100 simulations and retained sets at 76,839 prunings. Of those, 75,758 were on
deliberately small graphs. The search packed live lists to recover space 261 times,
231 while traversing a path. A regression test covers a shared child's other parent moving
into the slot being replaced.

**Switching searches at the same root.** After `search_explored`, ordinary `search` could
sort a move and prior away from their child and visits. Commit `32a1040` orders the root
before linking any child. Even then an early exit could skip a visited move beyond an
unvisited one. In 1,600 trials we scored every root move independently before each of
four ordinary simulations after exploration. Selection disagreed on 82 of 6,400 choices
on `9c836db` and none on `fb0c3cb`, which scans the full list when it has gaps. Self-play
disables reuse and ordinary matches never make this switch.

The layout in `9c836db` slowed down at zero or very small exploration constants.
Specializing the full scan in `fb0c3cb` removed a test on each move. In ten pairs of 108
searches to 4,000 visits on development-v3 lines at 5.5, 7 and 9 points, throughput
against `576660c` went from 0.897× to 1.177× at `--puct 0` (8 MiB) and from 0.870× to
1.149× at `--puct 0.00000001` (1 MiB). At the default PUCT constant, `fb0c3cb` and `9c836db`
agreed on all 528 ordinary searches in a direct replay on 12 further development-v3 lines
per size at 7 points. With 54,000 new simulations per turn, throughput rose 0.8% at 64 MiB
and 1.2% at 256 MiB.

**Browser.** In Chromium 151 with development packages of 0.23.0 at `576660c` and
`fb0c3cb`, 64 MiB and one thread, all 312 calls returned identical JSON. Eight lines at
7 points with 30,000 additional visits per turn gave 12.6% more throughput with reuse.
Eight fresh 135,000-visit searches gave 4.5% more. In Node 24.18.1 the first such search
after d4 c3 averaged 322 ms before and 293 ms after over four processes each. Later
searches after reset averaged 287 and 269 ms.

**Four threads.** These still use full lists. At 256 MiB with 550 ms per search, native
throughput rose 1.3% after two stones and 0.9% after ten in 32 fresh pairs each. Both
95% intervals from resampling blocks of four searches included zero. In Chromium 151 at
64 MiB and 7 points, four replays of the eight lines in both package orders averaged 0.7%
slower with reuse. On 24 more lines in both orders the candidate was 0.7% faster. Even
two copies of the old package inherited different visits (41.9 vs 43.7 million on those
24 lines), so the work of retaining the graph varies. Fresh searches on the same two
positions averaged 0.3% slower in both sets, about 0.4 ms. Comparing two copies of the
old package also gave differences of that size on individual positions. The one-thread
gain does not carry over reliably to four.

**Games.** Both one-thread gates used shuffled holdout-v3 at 7 points, 100 ms per move
and 256 MiB. The first, `9c836db` against `576660c`, scored 50.200% (714–706–580, paired
95% confidence sequence 49.795–50.624%, `continue`). The follow-up, `fb0c3cb` against
`9c836db`, scored 49.864% (249–251–236, 49.069–50.644%, `accept_null`). Only four of 368
pairs in the second gate scored other than half. That gate favored zero over +20 normalized
Elo. Neither gate ruled out a small loss. We kept the fixes and the speedup because
ordinary searches gave the same results at fixed work and ran faster. Against minimax
from their respective builds at 100 ms and default memory, the two candidates scored
69% and 70% in 100 games each on shuffled development-v3 at 7 points.

## 2026-12-18 — where does PUCT spend time between moves?

With the v0.23.0 net `mcts9/g000` fixed, advancing the root took 15.5 ms on average in a
profile of 80 native 100 ms searches at plies 10–29 (four lines, three distinct starts,
development-v3 at 7 points, one thread, 256 MiB). Looking up a new link averaged only 1.06
table probes. Scanning nodes in allocation order when the root changes, prefetching their
edges, and immediately following transpositions into the part already scanned reduced the
time to retain the same graph. Capacity pruning still uses depth-first marking.

- Reuse at fixed work, candidate `576660c` against `947f37a`. On ten further development-v3
  sequences at 7 points, 256 MiB, one thread, plies 10–31, 54,000 new simulations a turn in
  addition to the visits inherited from the preceding turn, total time fell from 13.59 s to
  12.84 s (1.058× throughput). Advancing the root accounted for 1.81 s and 1.06 s of that.
  At 64 MiB with 38,000 new simulations, eight other lines gave 1.042×. Replaying recorded
  moves at 256 MiB gave 1.044× on one thread and 1.092× on four. On one thread 1,831 searches
  and their 1,831 zero-visit probes agreed field for field, including searches with many
  prunings. A separate traversal agreed on the retained positions and order at 259 changes
  of root.
- Chromium 151, v0.23.0 against a development package of the same version with the change.
  At 64 MiB, eight lines adding 30,000 visits after a two-visit probe each turn gave 1.046×
  on one thread (312 identical results) and 1.043× on four (recorded replies). Fresh-root
  speed on one thread was about even natively and in Chromium. Across 64 fresh Chromium
  pairs with both package orders, two positions and 135k or 190k visits, the ratio was
  1.001×. Loading the release twice under different names gave 1.000× in 32 pairs.
  The four-thread fresh ratio ranged from 0.985× to 1.028×. Gains depend on reuse.
  With heavy pruning at 1 MiB the native harness gave 0.984×, then 0.996× in a repeat.
  The median of nine fresh searches after d4 c3 at that size on the actual binaries was
  1.000×. Advancing the root took under 1% of the repeat's time and improved from 23.1
  to 22.2 ms. The small loss in that harness was elsewhere in the search.
- The official one-thread `mcts-gate` on shuffled holdout-v3 at 7 points, 100 ms a move
  and 256 MiB scored 50.225% (706–697–597, 2,000 games, paired 95% sequence 49.890–50.630%).
  The estimate was +18.1 normalized Elo. LLR 2.892 fell short of 2.944, leaving `continue`.
  Only 12 of 1,000 pairs scored other than half. We kept the measured speed improvement
  with unchanged fixed-work results. The gate leaves a small loss possible.
- Against the same build's minimax on development-v3 at 7 points and 100 ms per move, with
  one thread per engine and default memory, MCTS scored 68.5% in 100 games (59–22–19,
  paired 95% sequence 59.7–77.0%).

**Move storage.** The following one-thread experiments used the new graph traversal with the
same net. Packing only the moves of positions with no children gave 0.996× throughput in eight
256 MiB replay sequences. Only 22% of move slots belonged to such positions. Evaluating just
their value, then computing the policy on a second visit, gave 0.908×.

The most promising prototype stored the four highest priors at non-root nodes and materialized
the full list before selecting the last of those four. It recomputes the policy, moves the
visited edges and repairs the links to them. Unvisited moves share the same first-play value,
so the leading unvisited prior bounds the skipped tail. With tiny priors it starts with all
moves. I screened widths 2, 4 and 8, then retested 4 on new development-v3 lines at 7 points,
adding 54,000 visits per move from ply 10 through 31.

- At 256 MiB over nine lines, the mean arena space occupied by nodes and move lists fell from
  35.72 to 20.89 MiB, excluding the table and including abandoned lists. Neither engine pruned,
  all 198 results matched, and throughput was 1.079× that of `576660c`.
- At 64 MiB over eight other lines it went from 12 prunings to 2 and ran at 1.021×.
  Of 176 results, 55 changed, including three best moves. In 200 games on shuffled
  development-v3 at 7 points, 100 ms and 64 MiB per engine, it scored 49.5% against
  `576660c` (70–72–58, paired 95% sequence 46.8–52.2%). Of 100 pairs, 98 were even.
  This is the next layout worth testing with multiple threads, self-play and WebAssembly.
  Different pruning can change the moves, so it needs its own strength gate.

**Endgame proofs.** On the same search I tested three one-thread proof prototypes in
`build/mcts-next/proof/`. They close only terminal positions, the last two squares or the last
four, propagate demonstrated wins, draws and losses, skip solved children, and stop at a
proven root. A separate Boolean minimax search checks whether the mover can force a win
and whether it can avoid losing. It verified 287,360 node results across 48 positions and
the three solvers, checking the move at each nonterminal proof too. The checks overlap.

- At 100 ms, 256 MiB, 7 points, on 32 development-v3 trajectories plus 16 with a changed
  last move, all at 17 and 18 empties, the four-empty variant reached 1.8× as many distinct
  positions and changed 15 of 96 root moves. It proved none of the roots. The oracle found
  every choice by both engines preserved the best possible win/draw/loss outcome, including
  at 4,000 visits. The four-empty variant proved 15 of 16 roots with 14 empties and none
  of 16 with 16 empties.
  Against `576660c` on development-v3 at 7 points, 100 ms and 256 MiB, it scored 50.25%
  (63–62–75, 200 games, paired 95% sequence 47.5–53.0%). Keep it experimental.
- A standalone alpha-beta endgame solver caches exact outcomes by ternary position keys
  and orders moves by both players' immediate score gains. Of the same 96 positions at
  17–18 empties, it solved 82 in under 100 ms. The slowest took 627 ms. I tested a 45 ms
  cap on 256 different positions, giving a fresh PUCT search the remaining time if interrupted.
  It proved 64, 58, 50 and 30 of 64 roots at 14, 16, 17 and 18 empties respectively. All 202
  proofs and moves agreed with the Boolean oracle. On the other 54 positions the fallback also
  kept the outcome, as did ordinary 100 ms PUCT on all 256. Mean total time was 29.45 ms,
  maximum 99.073 ms. These prototypes assume 7 points. The direct solver used up to 5 MiB
  beyond the PUCT budget. Its promise is fast certified outcomes. A proof of win, draw or
  loss leaves the exact point margin open.

The scripts, position selection, limitations and detailed timings are in
`build/mcts-next/README.md`. The earlier profiling is in `build/v023-graph-study/`.

## 2026-12-18: does 0.23.0 search as fast as 0.22.0?

Yes — minimax, random playouts, and earlier MCTS nets match 0.22.0, and default PUCT (`mcts9/g000`, `mcts-v4`) searches at `1.02x`–`1.34x` 0.22.0 (`mcts5/g002`, `mcts-v3`) on one thread natively (`0.94x`–`1.47x` in Chromium 151) and `1.00x`–`1.09x` on four threads natively (`1.00x`–`1.24x` in Chromium 151). Although `mcts-v4` adds the 32-unit policy residual on top of `mcts-v3`, `mcts9/g000`'s sharper policy concentrates visits deeper with more transposition hits after 10 stones.

Because 0.23.0 is the fourth release after 0.19.0 and did not change minimax shared-table thread operations, it was timed natively (medians of 5 alternating 1 s searches on release builds of `63c52f4` at version 0.23.0 vs `72894d5`) and in Chromium 151 (`docs/releasing.md`, Speed; 9 rounds each with 0.22.0 timed first and then second, 1 s searches on new engines from the released 0.22.0 package and 0.23.0's built at `63c52f4`), after `d4 c3` and after 10 stones (`a1 g7 d4 b6 f2 c3 e5 d2 d6 b4`):

- **Minimax, one thread:** native 0.994 and 1.005 (`7.17M` and `7.46M`); Chromium 0.986 and 0.994, then 0.988 and 1.000 (`5.00M`–`5.04M`).
- **Random playouts, one thread:** native 0.993 and 0.987 (`1.66M` and `1.85M`); Chromium 1.000 and 1.000, then 1.000 and 1.000 (`1.33M` and `1.40M`).
- **PUCT with the built-in net (`mcts9/g000` vs `mcts5/g002`), one thread:** native 1.024 and 1.336 (`0.62M` and `1.24M`); Chromium 0.935 and 1.472, then 0.957 and 1.444 (`0.43M`–`0.44M` and `0.78M`).
- **PUCT with the built-in net, four threads:** native 0.995 and 1.092 (`1.14M` and `1.72M`); Chromium 1.000 and 1.235, then 1.000 and 1.148 (`0.91M` and `1.32M`–`1.42M`, 1.7x–2.1x one thread).
- **PUCT with a fixed earlier net, one thread:** native with `mcts5/g002` 0.998 and 0.986 (`0.61M` and `0.91M`); Chromium with `mcts2/g000` 1.000 and 1.000, then 1.022 and 1.000 (`0.46M` and `0.50M`).

In the package minimax returns what 0.22.0 returns (all four option sets of `build/release-0.21.0/same.mjs` agreed), random playouts return what 0.22.0 returns, PUCT with `mcts9/g000` and `mcts2/g000` matches native `poe2_mcts` at 20,000 simulations, and the browser checks (`check`, `mcts`, and `stop`, plain and isolated) passed in Chromium 151 (6 of 6). Native `make full-check` (441 debug and 441 release tests, format-check, 82 clang-tidy files), `make exact-stress` (1,500 games each on 1 and 4 threads, 0 failures), `make training-test` (274 OK), and `make release-package` (`wasm_smoke` and `wasm_engine_instructions`) all passed. Scripts and logs are in `build/release-0.23.0/`.

## 2026-12-17: does an `mcts-v4` net beat `mcts5/g002` on the same data?

Yes: 52.8% after 354 games, `accept_alt`, where `mcts5/g003`, an `mcts-v3` net trained on the same
data, scored 50.4% over 2,000 games with no decision (`build/mcts-v4/g003w/`).

**The net.** `mcts-v4` ([mcts.md](mcts.md#mcts-v4)) is `mcts-v3` plus the 32-unit policy residual
of the previous entry, with int8 rows. One net, `mcts-v4-probe/g003w` (`c4fbbc12cc75`), was
trained by hand on `mcts5/g003`'s window (the train splits of `g003`, `g002`, and `g001`, 1,674,441
records) with `g003`'s settings and the residual's defaults (10 epochs, best at the 10th). No
self-play and no recipe; the net is not archived.
- Test split of `g003` (69,358 positions), against `mcts5/g003`: policy cross-entropy 1.3534
  against 1.4017, top move 0.827 against 0.828, value log loss 0.0982 against 0.0961.
- The value is a new draw of `mcts-v3`'s value fit: the same settings, but the GPU's sums made
  its epochs end differently (best epochs 37, 29, and 38 against 37, 37, and 37). So the value
  is a little worse, and the policy gained 0.048.
- The candidate check passed: the engine's outputs equaled the training package's on 2,048 test
  positions and every turn and mirror of them.

**The match.** It was played against `mcts5/g002` with the settings of an `mcts-training-gate`:
shuffled `holdout-v3` at 7 points, 100 ms a move, alternative 20 normalized Elo, up to 2,000 games,
6 workers. It was kept out of the ledger.

| New net | Games | Score | Normalized Elo | 95% sequence | Pairs 0 / ¼ / ½ / ¾ / 1 | Decision |
|---|---:|---:|---:|---|---|---|
| `mcts-v4-probe/g003w` | 354 | 52.8% (`143-123-88`) | +70 | 50.5% to 55.2% | 0 / 5 / 147 / 25 / 0 | `accept_alt` |
| `mcts5/g003` (gate) | 2,000 | 50.4% | +10 | 49.5% to 51.3% | | none |
| `mcts7/g000` (gate) | 1,052 | 49.7% | −7 | 48.3% to 51.0% | | `accept_null` |

A sequential test that stops early tends to overstate the effect, so +70 is likely high. The lower
end of the sequence, 50.5%, is about +12.

**Speed in play.**
- In 100 ms searches from 41 `development-v3` openings, it ran as many simulations as
  `mcts5/g002`: 3.24M to 3.25M in all, against 3.25M.
- Its leaf costs more. In one 400,000-simulation search, the leaf took 1.41G cycles against
  1.10G, about 700 ns against 550 as the previous entry measured. That search took 12.6% more
  cycles.
- Other positions make that up: the two nets grow different trees, and not every simulation
  evaluates a new position.

Conclusion: the policy residual is worth its leaf cost in play. On `mcts5`'s own data it gives the
first net since `mcts5/g002` that beats it at gate settings. Its value fit was a little worse than
`mcts5/g003`'s, so the policy is what won. Still untested:
- the match against minimax that follows MCTS gates;
- a match with `mcts5/g003` (the same data, `mcts-v3`), which would isolate the design;
- self-play by an `mcts-v4` net.

## 2026-12-17: what do 16 and 32 units of the policy residual cost as exact integers?

Almost nothing in accuracy, and 18% and 28% of a leaf evaluation in time (`build/mcts-v4-probe/`).

**The models.** The residual of the next entry was retrained (`d = 16`/16 units and `d = 32`/32
units, the same window, 10 epochs, one seed) on the integer `a1` of an `mcts-v3` value net
quantized as the trainer quantizes one. Its first layer is linear in the line embeddings, so it
folds into the table:
- `E'[c] = W1 E[c]` is one row of H values per marked pattern.
- A square's pre-activation is then the sum of four rows, plus a base for its phase and square
  class, plus `Wg a1 >> 8` once a position, plus its two gains times a weight each.
- The folded logits differed from the trained ones by at most 2.6e-6 nats.

**The integer scheme.** Every table is int16 at 2^10. Then `c = clamp(pre >> 2, 0, 255)`,
`a = c² >> 8`, and the logit gains `(a · w2 + 128) >> 8`, with `w2` at 2^10. The int8 variant
stores `E'` at 2^5 and widens and shifts its rows. Policy cross-entropy on the test splits:

| Scheme | 16 units, `g003`: all / close | `mcts7`: close | 32 units, `g003`: all / close | `mcts7`: close |
|---|---|---|---|---|
| floating point | 1.3569 / 1.0530 | 1.0215 | 1.3526 / 1.0315 | 0.9942 |
| int16 | 1.3569 / 1.0526 | 1.0211 | 1.3526 / 1.0316 | 0.9946 |
| int8 rows of `E'` | 1.3578 / 1.0569 | 1.0271 | 1.3531 / 1.0317 | 0.9927 |

The linear policy, trained on as well, scored 1.401 / 1.184 and 1.154.

- **int16 is safe on the data but not yet provably.** At 2^12 the 32-unit pre-activations reach
  34,960 and overflow int16. At 2^10 the largest on the test splits was 8,737. With gains up to
  255 and every context term at its worst, the bound is 80,829. An engine version would need a
  clamped context, clamped gain inputs, or limits on the tables to prove int16 safe, as
  `mcts-v3`'s value proves its sums.
- **C++ matched the simulation exactly.** A copy of `engines/mcts/src/net.cpp` added the residual
  to `evaluate_leaf_v3` with AVX2, built with the release build's compiler and flags. Its logits
  equaled the Python simulation's on all 1,442,251 legal squares of `g003`'s 69,358 test
  positions, for both sizes, both table layouts, and int8 rows.
- **Time.** These are leaf evaluations with priors, the median of 9 passes over the 69,358
  positions, on a quiet machine with warm caches:

| Leaf | ns | vs `mcts-v3` | Net file |
|---|---:|---:|---:|
| `mcts-v3` | 546 | – | 128.5 KB |
| 16 units, int16 rows | 644 | +18% | 247 KB |
| 16 units, int8 rows | 647 | +18% | 190 KB |
| 32 units, int16 rows | 701 | +28% | 366 KB |
| 32 units, int8 rows | 697 | +28% | 252 KB |

- **Table layout.** Rows indexed by raw pattern and place (22,932 per phase-free table) were no
  faster than rows indexed by class (3,574 rows behind a 22,932-entry class index), at 4 to 8
  times the memory.
- **Not measured:**
  - a search, where the tree competes for the caches;
  - 128-bit vectors, which SSE4.1 builds and the browser package use, and where 32 units take
    twice the registers of 16;
  - play.

  At `mcts5/g000`'s 683k simulations a second (1,464 ns each), 98 ns more a leaf would be about 6%
  fewer simulations, and 151 ns about 9%.

Conclusion: the fold is exact, and int16 costs nothing. int8 rows halve the table at no cost in
speed, and lose 0.004 on close positions with 16 units and nothing measurable with 32. 32 units
cost 8% more a leaf than 16, about 3% of a simulation, for 0.004 less policy loss overall and 0.02
to 0.03 less on close positions. With int8 rows the 32-unit net is 252 KB.

## 2026-12-17: can a small nonlinear policy take the conv net's lead in close positions?

Yes, when it reads the value net's hidden units. `mcts-v3`'s linear policy was started at
`mcts5/g003`'s weights and trained on, with a residual added to each legal square's logit:

```text
e(s)     = sum, over the scoring lines through s, of E[marked pattern]   (d values)
h(s)     = SCReLU(W1 [e(s), own gain, opponent gain, square class] + b[phase] + Wg h1)
logit(s) = linear(s) + w2 · h(s)
```

- `E` has one row per marked pattern of `mcts-v2` (3,573), shared by all phases.
- `h1` is the 64 hidden units of an `mcts-v3` value net fitted as the trainer fits one, frozen. A
  search evaluates it at every node anyway.
- Training was AdamW on the train splits of `mcts5`'s `g001` to `g003` (1,674,441 positions), 10
  epochs, with the epoch chosen on `g003`'s validation split; one seed each
  (`build/mcts-ceiling/policy_probe.py`).

These are the test splits, policy cross-entropy with the KL in brackets:

| Policy | `mcts5/g003`: all | close (13%) | decided (87%) | `mcts7/g000`: all | close (43%) | Added weights |
|---|---|---|---|---|---|---:|
| linear, trained on | 1.401 (0.175) | 1.184 (0.622) | 1.434 (0.108) | 1.265 | 1.154 | 0 |
| conv net (previous entry) | 1.398 (0.172) | 1.048 (0.487) | 1.451 (0.125) | 1.177 | 0.993 | – |
| `h1` only (`d = 0`, 16 units) | 1.386 (0.160) | 1.143 (0.582) | 1.423 (0.097) | 1.235 | 1.111 | 1,361 |
| patterns only (`d = 16`, 16 units) | 1.397 (0.171) | 1.159 (0.598) | 1.433 (0.107) | 1.252 | 1.132 | 57,777 |
| **patterns and `h1`** (`d = 16`, 16 units) | **1.359 (0.134)** | **1.061 (0.500)** | **1.405 (0.078)** | **1.184** | **1.035** | 58,801 |
| patterns and `h1` (`d = 32`, 32 units) | 1.355 (0.129) | 1.039 (0.478) | 1.403 (0.076) | 1.167 | 1.003 | 118,113 |

- **Overall:** with both inputs, the policy is 0.041 closer to its searches' visits than the linear
  one. That is twice what the whole generation from `mcts5/g002` to `g003` gained (0.019). Its
  validation loss was 1.3160, against the conv net's 1.3560.
- **Close positions:** it takes 0.123 of the conv net's 0.136 lead there. Doubling its width takes
  the rest and passes the conv net, so most of the gain is in the small version.
- **The inputs need each other.** Each alone gives 0.02 to 0.04 on close positions, and together
  0.12. The value net's hidden units tell the policy what the whole board is like; the patterns
  tell it what each move does. The linear policy can only add the two.
- **Not measured:** speed and play.
  - The residual costs, per legal square, four embedding rows of 16 and a layer of 16 × 18, and per
    position a layer of 16 × 64. An `mcts-v3` net reads a position in 309 ns.
  - The models here are floating point. Like `mcts-v3`'s value, the residual would have to be
    quantized to integers.

Conclusion: a policy of `mcts-v3`'s line patterns and the value net's 64 hidden units, with one
layer of 16 units, matches the 461k conv net on the positions that decide games and beats it
elsewhere. It is the strongest offline candidate for `mcts-v4`. What it costs in simulations a
second, and whether it wins games, needs an engine prototype.

## 2026-12-17: does training `mcts-v3`'s value on the search's root value help?

No. Blending the search's root value into the value target only makes the net less confident, which
helps close positions and hurts decided ones. A final-margin head on the 32-unit layer, dropped at
export, changed nothing (`build/mcts-ceiling/value_probe*.py`, `value_platt.py`).

Each value net was trained as the trainer trains `mcts5/g003`'s: the same window, weight decay 1e-2,
40 epochs, and the epoch chosen on `g003`'s validation split against results. Each fit took 25 s,
and the outcome-only fit reproduced `mcts5/g003` (test log loss 0.0960 against 0.0961). The table is
log loss on `g003`'s test split against the games' results:

| Value target | Seeds | All | Close | Decided |
|---|---:|---|---|---|
| result | 4 | 0.0965 | 0.586 (0.582 to 0.593) | 0.0224 |
| `0.75 result + 0.25 root value` | 1 | 0.0963 | 0.558 | 0.0264 |
| `0.5 result + 0.5 root value` | 1 | 0.0998 | 0.552 | 0.0314 |
| `0.25 result + 0.75 root value` | 1 | 0.1045 | 0.555 | 0.0364 |
| `0.5` blend in close positions only | 3 | 0.0955 | 0.566 | 0.0244 |
| `0.25 result + 0.75` calibrated root value | 3 | 0.0952 | 0.577 | 0.0223 |
| result, with a final-margin head of weight 0.1 / 0.3 | 1 | 0.0961 / 0.0969 | 0.582 / 0.591 | 0.0226 / 0.0222 |

- **The root value is underconfident.** On the training positions, a root value of 0.79 won 95%
  and one of 0.21 won 5%. Fitted to results, the calibrated value is
  `sigmoid(2.19 logit(root value) + 0.02)`.
- **Calibrated blends:** they keep decided positions as they were, and gain about 0.01 on close
  ones, which is within two standard deviations of the seeds.
- **The raw blends' gain on close positions is only confidence.** Scale the logit of the
  result-only net by 0.60, fitted on close validation positions. Its close test loss falls to
  0.544, below every blend. Under the same fit, the 0.5 blend reaches 0.546 and the close-only blend
  0.557. That run's result-only net scored 0.575 as trained; fits on the GPU differ from run to
  run.
  - The result-only net is overconfident in close positions, and the blends make it less so.
  - One map fitted on all validation positions makes every variant equal within noise
    (0.094 to 0.095 overall).
- **The search remains far ahead:** 0.457 on close positions. A net trained toward it learns its
  confidence, not what its lookahead knows.

Conclusion: the value head gains nothing from root values or margins at this data. Its
overconfidence in close positions is a question for the search: how strongly PUCT weighs a value
against its prior. That is not a matter for the training target.

## 2026-12-17: has `mcts5` reached the capacity of `mcts-v3`?

Mostly not. The conv net of the 2026-12-15 capacity probe (6 residual blocks of 64 channels,
461,111 weights, 7.5 times `mcts-v3`'s 61,001) was trained on exactly what `mcts5/g003` trained on:
the train splits of `mcts5`'s `g001` to `g003`, 1,674,441 positions, for 12 epochs. It was still
improving slightly at the last epoch. On the average position it does no better than `mcts5/g003`,
and its value is worse. Its one clear lead is the policy in close positions
(`build/mcts-ceiling/`).

These are the test split of `mcts5/g003`'s corpus (`mcts5/g002`'s games). Cells give policy
cross-entropy, its excess over the visits' own entropy (the KL, in brackets), and value log loss
against the games' results. A record is close when its root value lies within 0.15 to 0.85:

| Model | All | Close (13%) | Decided (87%) |
|---|---|---|---|
| conv net | **1.398** (0.172) / 0.115 | **1.048** (0.487) / 0.621 | 1.451 (0.125) / 0.038 |
| `mcts5/g003` | 1.402 (0.176) / **0.096** | 1.186 (0.624) / **0.580** | **1.434** (0.108) / **0.023** |
| `mcts5/g002` | 1.420 (0.195) / 0.104 | 1.241 (0.679) / 0.628 | 1.447 (0.121) / 0.025 |
| the search's own root value | – / 0.083 | – / 0.457 | – / 0.026 |

- **Overall:** the conv net is no better on the average position. Trained on `g003`'s corpus
  alone (555,004 positions, 16 epochs), it scored 1.412 / 0.124 overall and 1.072 / 0.653 on close
  positions. On `mcts3`'s games (2026-12-15) the same net was 0.19 ahead of a linear policy of line
  patterns; on `mcts5`'s it is 0.004 ahead of `mcts-v3`'s.
- **Close positions:** here the conv net is clearly ahead. Its policy is 0.138 better, which closes
  22% of the KL that separates `mcts5/g003` from its search. It also carries further. On
  `mcts7/g000`'s test split it scored 1.177 (close 0.993), against 1.266 (1.156) for `mcts5/g003`
  and 1.230 (1.065) for `mcts7/g000`, which trained on those games.
- **The linear policy is at the limit of its form:**
  - every `mcts5` fit chose the grid's smallest L2 (1e-6);
  - validation loss was never above train loss;
  - Adam continued from `mcts5/g003`'s weights lowers the validation loss only from 1.3604 to
    1.3598.
- **Each generation learns only what a static net can:** `mcts5/g002`'s policy is 0.195 from its
  own searches' visits. `mcts5/g003`, trained on them, is 0.176 from them, and the conv net 0.172.
  On close positions 0.49 remains even for the conv net: what lookahead finds and the position alone
  does not show.
- **The value is short of data rather than capacity.** `mcts-v3` beats the conv net, and its train
  loss lies below its validation loss (`mcts7/g000`: 0.316 against 0.333).
- **Top-move agreement does not compare designs here.** The conv net matches the search's top move
  less often (74.4% against 82.8%, counting a tie for the most visits as a match) at the same
  cross-entropy. Where every move wins, the visits follow the guiding net's priors. In close
  positions it agrees more often (66.8% against 63.8%).

Conclusion: the slowing ladder (+101, +36, +28, +10 nElo) is mostly the self-play loop settling at
what its searches can still teach a static net, not `mcts-v3` running out of room. The one limit of
the design measured here is the linear policy in close positions. No net in this entry has played
a game: offline losses bound what a design can learn, not how it plays.

## 2026-12-17: does `mcts7` (`mcts6` without the duplicates) climb past `mcts5/g002`?

No, but it tied. `mcts7/g000` (`dc32a78be3f4`) scored **49.7%** against its parent `mcts5/g002`
(`27d65796ad15`) in 1,052 games (`369–375–308`, `−6.9 nElo`, 95% betting confidence sequence
`48.3%–51.0%`, `LLR −2.946` vs `−2.944`, **`accept_null`**; 526 pairs: `5–31–455–35–0`, 35 won
pairs vs 36 lost) on `holdout-v3` at 7 points and 100 ms/move. `mcts6/g000` had scored 44.4%. The
run took `41m 06s`.

Its self-play (`mcts7.toml`) was `mcts6`'s with these changes:
- full searches' moves drawn from raw visits;
- fast moves at temperature 1;
- a late temperature decaying from 1 to 0.25 with a half-life of 3 plies;
- 62.5% of start plies drawn from `mcts5/g002`'s policy at temperature 1.4, 15% from minimax,
  10% from `pattern-gain`, 10% from playouts, and 2.5% random;
- full searches for 20% of decided moves.

It recorded 1,207,766 positions, **878,052** of them distinct, against `mcts6`'s 283,640. `g000`
trained on 702,136 of them, with `l2 = 1e-6` and `value_weight_decay = 1e-3` (`test CE 1.2296`,
`top-1 69.7%`, `LL 0.3453`, `ECE 0.0083`). `mcts5/g002` had trained on 1,689,475 positions over
three generations.

The test splits are the same positions in every corpus, so each net was scored on others' test
splits too (`build/mcts7-analysis/`). The most telling is `mcts5/g003`'s corpus, `mcts5/g002`'s
own games at 4,000 simulations, the closest to how the gate plays. A record is close when its
root value lies within 0.15 to 0.85:

| Net | All: CE / top-1 / value LL | Close (13%) | Decided (87%) |
|---|---|---|---|
| `mcts5/g000` | 1.474 / 79.5% / 0.118 | 1.333 / 61.4% / 0.676 | 1.495 / 82.3% / 0.033 |
| `mcts5/g001` | 1.436 / 83.1% / 0.108 | 1.271 / 62.7% / 0.640 | 1.461 / 86.2% / 0.027 |
| `mcts5/g002` | 1.420 / 84.6% / 0.104 | 1.241 / 63.0% / 0.628 | 1.447 / 87.8% / 0.025 |
| `mcts7/g000` | 1.441 / 77.1% / 0.116 | **1.129 / 63.6% / 0.627** | 1.488 / 79.2% / 0.039 |

- **Close positions:** `mcts7/g000` equals `mcts5/g002`, the stronger net there, in value and
  top move, and its policy is better. Decided positions rarely change a result (`mcts5/g003`'s
  at 0.85 to 0.95 scored 0.992 for the side ahead), so that fits the tie.
- **Decided positions:** it is worse, for two reasons.
  - Its value targets there are noisier. Positions whose search gave the side to move 0.85 to 0.95
    scored 0.964 for that side in `mcts7`'s games, against 0.992 in `mcts5/g003`'s, because the
    late temperature lets the side ahead throw games away.
  - Top-move agreement on a net's own games favors that net. Where every move wins, PUCT's visits
    follow the priors, so `mcts5/g002`'s searches pick `mcts5/g002`'s top prior. The same effect
    shows on `mcts7`'s corpus, which `mcts5/g002` played: there it agrees with the top move more
    often than `mcts7/g000` does (71.2% against 69.7%).
- **A sharper policy:** trained on pruned visits (target entropy 0.83, against 1.27 for
  `mcts5`'s raw visits), `mcts7/g000`'s policy averages 1.19 nats of entropy on `mcts5/g002`'s
  games against 1.47. In close positions its top move has a prior of 0.57 against 0.47. The gate
  searched both with the PUCT constant 1.0 and first-play reduction 0.2 chosen for `mcts5`'s
  flatter nets.

Conclusion: removing the duplicates turned a −105 nElo loss into a tie from one generation of
data. Three things are left that a next run could change: the value targets made noisier by the
late temperature, the 2.4 times smaller training set, and a policy sharp enough that the search
constants tuned for `mcts5` may no longer suit it. None of the three has been tested on its own.

## 2026-12-17: which self-play settings undo `mcts6`'s duplicate positions?

Chunks of `mcts6`'s self-play were played with each change and compared by the share of recorded
positions that are distinct. The changes were drawing full searches' moves from raw visits, fast
moves before ply 12 at temperature 1 instead of 0.5, a late temperature instead of the most
visited move, a wider engines' start mix, and full searches for 20% of decided moves instead of
10%. Each chunk was the same games of `mcts5/g002` (seed 1, 14 workers, 32 to 39 s per 5,000
games), and the new settings, all off, reproduced `mcts6`'s first chunk byte for byte.

| Self-play | Distinct after 5,000 games | 20,000 | Close records | Close late moves not the most visited |
|---|---:|---:|---:|---:|
| `mcts6` | 52% | 38% | 66% | 0% |
| raw visits, fast τ 1, late τ 0.25, starts 40/20/15/15/10 | 77% | 68% | 58% | – |
| the proposal, start search τ 1.5 | 89% | 84% | 36% | 5.0% |
| the proposal, start search τ 2.0 | **92%** | **87%** | 33% | 4.9% |
| the proposal, start moves from the policy at τ 1.4 | 88% | 81% | 41% | 5.0% |
| `mcts5/g000` (every move recorded) | 91% | 87% | 21% | 0% |

The proposal combines five settings:
- full searches' moves drawn from their raw visits;
- fast moves before ply 12 at temperature 1;
- a late temperature from ply 12, decaying from 1 to 0.25 with a half-life of 3 plies;
- start plies 62.5% from the self-play search with Dirichlet noise 0.25 and a root first-play
  reduction of 0, 15% minimax, 10% `pattern-gain`, 10% playouts, and 2.5% random moves;
- full searches for 20% of decided moves.

A floor of 0.30 instead of 0.25 changed nothing at 5,000 games (89%). Holding the late temperature
at 0.25 without a decay gave 88%.

A record is close when its root value lies within 0.15 to 0.85. Close records fall from 66% to
about a third because a fifth of decided moves are recorded now, and because the wider starts and
the late temperature decide games sooner: a quarter of the records are decided positions before
ply 24, against 12% in `mcts6` and 26% in `mcts5`.

Conclusion: the proposal at start search temperature 2 makes a corpus as distinct as `mcts5`'s, at
an estimated 900,000 distinct positions for 100,000 games (extrapolated from 20,000), more than three times `mcts6`'s 283,640. It
still keeps a larger share of close positions than `mcts5` did. Scripts and results are in
`build/mcts6-selfplay/bench/` and `build/mcts7-selfplay/`.

## 2026-12-17: does KataGo-style self-play (`mcts6`) climb past `mcts5/g002`?

No. `mcts6/g000` (`7d9a986af9de`) lost its gate to its parent `mcts5/g002` (`27d65796ad15`). It
scored **44.4%** in 196 games (`63–85–48`, `−104.9 nElo`, 95% betting confidence sequence
`39.8%–48.5%`, `LLR −2.961` vs `−2.944`, **`accept_null`**; 98 pairs: `2–21–72–3–0`, 3 won pairs
vs 23 lost) on `holdout-v3` at 7 points and 100 ms/move. `g001` and `g002` were not started. The
run took `24m 50s`.

Its self-play (`mcts6.toml`) played 100,000 games of `mcts5/g002` with these settings:
- an 80% handicap core of 6 to 8 points;
- start plies played by engines, the fast self-play search for 80% of games;
- playout caps of 6,000 and 500 simulations;
- root noise, forced playouts, and policy target pruning on full searches;
- temperature 1 on pruned visits and 0.5 on fast moves before ply 12, then the most-visited move.

The games recorded 1,080,967 positions, about two thirds of them close (root value within 0.15 to
0.85), but only **283,640** were distinct by board and handicap (226,937 train). `mcts5/g001`'s
20,000 games had given 701,124. So `g000` trained on 7.4 times fewer distinct positions than
`mcts5/g002`'s window (1,689,475). The fit reached policy `l2 = 1e-6` (`test CE 1.1568`,
`top-1 64.0%`) and `value_weight_decay = 1e-2` (`test LL 0.5101`, `ECE 0.0377`). These are not
comparable with `mcts5`'s, whose test positions were mostly decided.

The copies come from the start mix and the move temperatures, not from the handicaps: ignoring the
handicap still leaves only 226,365 distinct boards. Average copies of each position, counted within
the games of each start source (`build/mcts6-selfplay/dups/`):

| Start plies played by | Games | Start position | Self-play moves before ply 12 | Ply 13 on |
|---|---:|---:|---:|---:|
| fast self-play search | 80% | 4.54 | 12.95 | 4.37 |
| minimax | 7.5% | 1.38 | 2.21 | 1.34 |
| pattern-gain | 5% | 1.23 | 1.74 | 1.19 |
| random playouts | 5% | 1.13 | 1.25 | 1.04 |
| random moves | 2.5% | 1.12 | 1.18 | 1.03 |

Three things narrow the games:
- **The fast start search is narrow.** It gives a position the same result in every game, and at
  200 simulations and temperature 1.2 it repeats its start positions 4.5 times.
- **The temperature moves are sharp.** Pruned targets leave 2.76, 1.92, and 1.64 effective moves
  (`exp(entropy)`) at plies 0–3, 4–7, and 8–11, where `mcts5`'s raw visits left 4.6, 4.5, and
  5.1. Fast moves at temperature 0.5 are sharper still.
- **Nothing widens the game after ply 12.** Every move from there is the most-visited move of a
  search that is deterministic per position, so a duplicate at ply 12 stays one to the end of the
  game. `mcts5/g000` repeated each position from ply 13 on only 1.13 times.

This is the same narrowing that held `mcts4` back (217,528 distinct positions from `start_plies = 0`).

Conclusion: `mcts6` is kept as a failed experiment and archived. The narrow corpus is the leading
explanation for the loss, but it is not proven. Two other changes were not tested on their own:
the value net learning mostly from close positions, and the pruned policy targets. The next run,
`mcts7`, starts only once its self-play settings give a corpus about as distinct as `mcts5`'s,
checked on a small corpus first.

## 2026-12-17: does 0.22.0 search as fast as 0.21.0?

Yes — minimax and random playouts match 0.21.0, and default PUCT (`mcts5/g002` with `--first-play-reduction 0.2`) searches **faster** in simulations per second than 0.21.0 (`mcts4/g000` with no reduction), both natively and in Chromium 151. Even though a single `mcts-v3` evaluation takes ~309 ns natively against ~204 ns for `mcts-v2`, `mcts5/g002`'s sharper policy and the 0.2 first-play reduction concentrate visits onto deeper lines with more transposition hits, so fewer simulations expand a new leaf.

Because 0.22.0 is the third release after 0.19.0 and did not change shared-table thread operations, it was timed natively (medians of 5 alternating 1 s searches on release builds of `8a7b7fe` vs `d0789f1`) and in Chromium 151 (`docs/releasing.md`, Speed; 9 rounds each with 0.21.0 timed first and then second, 1 s searches on new engines from the released 0.21.0 package and 0.22.0's built at `8a7b7fe`), after `d4 c3` and after 10 stones (`a1 g7 d4 b6 f2 c3 e5 d2 d6 b4`):

- **Minimax, one thread:** native 1.036 and 1.025 (`7.29M` and `7.53M`); Chromium 0.988 and 0.996, then 1.000 and 1.000 (`5.04M`–`5.08M`).
- **Random playouts, one thread:** native 1.004 and 1.005 (`1.68M` and `1.86M`); Chromium 1.000 and 1.000, then 1.000 and 1.000 (`1.33M` and `1.40M`).
- **PUCT with the built-in net (`mcts5/g002` + FPU 0.2 vs `mcts4/g000` + FPU 0), one thread:** native 1.048 and 1.270 (`0.62M` and `0.93M`); Chromium 1.146 and 1.082, then 1.146 and 1.082 (`0.47M` and `0.53M`).
- **PUCT with the built-in net, four threads:** native 1.030 and 1.126 (`1.13M` and `1.58M`); Chromium 1.057 and 1.094, then 1.057 and 1.097 (`0.92M` and `1.13M`–`1.16M`, 2.0x–2.2x one thread).
- **PUCT with a fixed earlier net, one thread (FPU 0.2 vs 0):** native with `mcts4/g000` 0.946 and 1.024 (`0.56M` and `0.75M`); Chromium with `mcts2/g000` 0.920 and 0.962, then 0.920 and 0.962 (`0.46M` and `0.50M`).

In the package minimax returns what 0.21.0 returns (all four option sets of `build/release-0.21.0/same.mjs` agreed), random playouts return what 0.21.0 returns, PUCT with `mcts5/g002` and `mcts2/g000` matches native `poe2_mcts` at 20,000 simulations, and the browser checks (`check`, `mcts`, and `stop`, plain and isolated) passed in Chromium 151 (6 of 6). Native `make full-check` (419 debug and 419 release tests, format-check, 82 clang-tidy files), `make exact-stress` (1,500 games each on 1 and 4 threads, 0 failures), `make training-test` (263 OK), and `make release-package` (`wasm_smoke` and `wasm_engine_instructions`) all passed. Scripts and logs are in `build/release-0.22.0/`.

## 2026-12-17: where does `mcts5` (`mcts-v3`) plateau, and how strong is `mcts5/g002`?

`mcts5/g003` (`14e81b60c074`) plateaued right behind `mcts5/g002` at **50.4%** (`725–710–565`,
`+10.0 nElo`, 95% betting confidence sequence `49.5%–51.3%`, `LLR -0.024`, `continue` at 2,000
games; 1,000 pairs: `1–57–869–72–1`, `73` won pairs vs `58` lost, `86.9%` tied `1–1`) on
`holdout-v3` at 7 points and 100 ms/move. Its corpus (`20,000` games of `mcts5/g002`, `4,000`
simulations, `start_plies = 16`) stayed diverse at **694,061** unique positions (`1,674,441` pure
`mcts-v3` train records across `g001 + g002 + g003`, `49m 50s` total; `l2 = 1e-6`, `test CE 1.4017`,
`top-1 82.8%`; `value_weight_decay = 1e-2`, `best_epoch = 37/40`, `0` clipped weights, `test LL`
`0.0961`, `ECE 0.0043`).

Across `mcts5`'s ladder (`+101.0` → `+35.6` → `+28.2` → `+10.0 nElo`), **`mcts5/g002`**
(`27d65796ad15`) is the accepted peak. Head-to-head comparisons of `mcts5/g002` on shuffled
`development-v3` (seed 1, 7 points, 100 ms/move, one thread each, `--no-ledger`,
`build/mcts5-bench/`):

| Opponent | Games | W–L–D | Score | 95% CS | `nElo` | Pairs (`W–W·W–D·1–1·L–D·L–L`) |
|---|---:|---|---:|---|---:|---|
| `mcts4/g000` (`mcts-v2`) | 400 | 188–121–91 | **58.4%** | 55.4%–62.3% | **+129.7** | `16·37·145·2·0` (`53–2`) |
| `poe2_minimax` (`run2/g000`) | 200 | 117–46–37 | **67.8%** | 62.2%–73.9% | **+231.8** | `18·35·47·0·0` (`53–0`) |
| `mcts3/g000` (`mcts-v1`) | 200 | 111–44–45 | **66.8%** | 60.9%–73.6% | **+199.4** | `22·24·53·1·0` (`46–1`) |
| `mcts2/g000` (`mcts-v0`) | 200 | 115–45–40 | **67.5%** | 62.0%–73.7% | **+227.8** | `18·34·48·0·0` (`52–0`) |
| UCB1 random playouts | 200 | 154–20–26 | **83.5%** | 77.0%–89.4% | **+416.5** | `54·26·20·0·0` (`80–0`) |

On the exact same `development-v3` openings, `mcts4/g000` with `first_play_reduction = 0.2` had
scored `63.5%` (`+142 nElo`) against `poe2_minimax` (`run2/g000`) and `76.0%` against random
playouts (2026-12-16). Across all 600 pairs (1,200 games), `mcts5/g002` won `284` pairs, lost `3`,
and suffered zero `0–2` losses.

Conclusion: `mcts5/g002` is `+130 nElo` above `mcts4/g000` and `+232 nElo` above minimax
`run2/g000`, ready to become `poe2_mcts`'s new built-in net for `0.22.0`.

## 2026-12-17: does `mcts5` (`mcts-v3`) keep climbing to `g002` on a full 3-generation window?

Yes — a third straight gate win (`accept_alt`). `mcts5/g002` (`27d65796ad15`) beat `mcts5/g001`
(`2e46de62f5db`) at **51.0%** in **1,014 games** (`361–340–313`, **`+28.2 nElo`**, 95% betting
confidence sequence `49.8%–52.3%`, `LLR +2.988` vs `+2.944`, `accept_alt`; 507 pairs:
`1–19–446–40–1`, `41` won pairs vs `20` lost) on `holdout-v3` at 7 points and 100 ms/move (one
thread each), bringing `mcts5` to `~+165` cumulative `nElo` above `mcts4/g000`.

`mcts5/g001`'s `20,000` self-play games (`4,000` simulations, `start_plies = 16`, `4–10` pt
handicaps, no self-play FPU reduction) produced **701,124** unique positions (`560,225` train /
`70,440` val / `70,459` test — zero diversity decay across all three generations), giving
`1,689,475` train records across the full `window = 3` (`g000 + g001 + g002`). The generation took
`38m 18s` (`7.0` min self-play, `18.2` min training, `12.9` min build/gate): policy L-BFGS picked
`l2 = 1e-6` (`test CE 1.4673`, `top-1 83.5%`), and as the training window reached `1.69M` records,
the GPU NNUE value fit (`value_weight_decay = [1e-3, 1e-2, 3e-2]`, `value_epochs = 40`) shifted
lighter to `1e-3` (`best_epoch = 37/40`, `val LL 0.0858`, quantized `0.0857`, `0` clipped weights,
val `ECE 0.0018`; sealed test `value LL 0.0962`, `Brier 0.0179`, `ECE 0.0026`).

Conclusion: `mcts5` continues climbing cleanly at `+28 nElo` on its third generation with no
diversity collapse, and optimal `value_weight_decay` scaled monotonically lighter with window size
(`3e-2` → `1e-2` → `1e-3`), so `g003` returns to `[defaults.training]` (`[1e-4, 1e-3, 1e-2]`).

## 2026-12-17: can `mcts5` (`mcts-v3`) climb to `g001` from its own self-play?

Yes — the first MCTS `g001` to pass a gate (`accept_alt`). `mcts5/g001` (`2e46de62f5db`) beat
`mcts5/g000` (`b10503d9bb13`) at **51.4%** in **696 games** (`257–237–202`, **`+35.6 nElo`**,
95% betting confidence sequence `49.9%–53.2%`, `LLR +3.036` vs `+2.944`, `accept_alt`; 348 pairs:
`0–16–298–32–2`, `34` won pairs vs `16` lost, zero `0–2` losses) on `holdout-v3` at 7 points and
100 ms/move (one thread each). Earlier `g001` attempts collapsed (`mcts2/g001`: `43.2%`, `-60 nElo`)
or stalled (`mcts4/g001`: `51.1%`, `+18.3 nElo`, `continue` at 2,000 games).

`mcts5/g000`'s `20,000` self-play games (`4,000` simulations, `start_plies = 16`, `4–10` pt
handicaps, no self-play FPU reduction) produced **699,674** unique positions (`559,212` train /
`70,052` val / `70,410` test — nearly no diversity drop from `g000`'s `713,008`), giving
`1,129,250` train records in the `window = 3` pool (`g000 + g001`). The entire generation finished
in `28m 42s` (`6.9` min self-play, `12.3` min training, `9.3` min build/gate): policy L-BFGS picked
`l2 = 1e-6` (`test CE 1.5315`, `top-1 82.1%`), and the GPU NNUE value fit
(`value_weight_decay = [1e-3, 1e-2, 3e-2]`, `value_epochs = 40`) picked the middle value `1e-2`
(`best_epoch = 37/40`, `train LL 0.0878`, `val LL 0.0871`, `0` clipped weights; sealed test
`value LL 0.0907`, `Brier 0.0178`, `ECE 0.0031`).

Conclusion: `mcts-v3` + `start_plies = 16` + `window = 3` removes both the diversity collapse and
the value ceiling that blocked `mcts2` and `mcts4` at `g001`, enabling genuine self-play climbing.

## 2026-12-17: how strong is `mcts5/g000` (`mcts-v3`) against `mcts4/g000` (`mcts-v2`)?

Much stronger: `mcts5/g000` (`b10503d9bb13`) cleared its gate in just **226 games** at **56.2%**
(`95–67–64`, **`+101.0 nElo`**, 95% betting confidence sequence `52.2%–61.2%`, `LLR +2.948` vs
`+2.944`, `accept_alt`; 113 pairs: `0–3–86–17–7`, `24` won pairs vs `3` lost, zero `0–2` losses)
on `holdout-v3` at 7 points and 100 ms/move (one thread each, engine default `first_play_reduction`
`0.2`).

`mcts5.toml` trains `mcts-v3` (exact-integer `16`-dim line-embedding NNUE value head + `mcts-v2`
policy) from `mcts4/g000`'s self-play with `20,000` games of `4,000` simulations, `start_plies = 16`,
`temperature_plies = 12`, `4–10` pt handicaps, and no self-play FPU reduction (`first_play_reduction`
omitted so self-play keeps broader root exploration while gates use `0.2`). That yielded **713,008**
unique positions (`570,038` train / `71,561` val / `71,409` test — `3.3×` `mcts4/g001`'s `217,528`).
Training took `5.9` min total (`15m 44s` end-to-end including `5.8` min self-play and `3.9` min
build/gate): policy L-BFGS picked `l2 = 1e-6` (`test CE 1.7702`, `top-1 72.1%`), and the GPU NNUE
value fit (`value_epochs = 40`, `value_batch_size = 4096`, `value_lr = 3e-3`) picked
`value_weight_decay = 1e-2` (`best_epoch = 27/40`, `0` clipped weights, `test LL 0.1226`, `Brier`
`0.0243`, `ECE 0.0064`). Candidate inference ran at `3.22M pos/s` (`310 ns/pos`) and search at
`683k sims/s`.

Conclusion: replacing `mcts-v2`'s linear value head with `mcts-v3`'s NNUE plus mixed starts
(`start_plies = 16`) and `4,000`-sim self-play delivers `+101 nElo` in a single 16-minute
generation while opening the door to multi-generation `window = 3` climbing (`g001+`).

## 2026-12-16: can `mcts4` (`mcts-v2`) climb to `g001` with `window = 3`?

Just barely, below the +20 nElo gate bar. Adding `window = 3` to `mcts4.toml` (training on
`g000 + g001`, 515,450 train records; `start_plies = 0`, 10,000 games of `mcts4/g000` at 2,000
simulations and 4–10 pt handicaps) prevented the collapse that sank `mcts2/g001` (43.2%), but
`mcts4/g001` (`97060a938a1b`) finished at **51.1%** (`731–687–582`, 2,000 games on `holdout-v3` at
7 points and 100 ms/move; 1,000 pairs: `13–93–752–121–21`, `568` W–L + `184` D–D, `142` won pairs
vs `106` lost, `+18.3 nElo`, LLR `+2.756` vs `+2.944`, decision **`continue`**; `g002` and `g003`
not started).

Cross-corpus evaluation explains why the gain was modest: `mcts4/g000`'s sharp policy narrowed its
10,000 empty-board games to only **217,528** distinct positions (vs 360,439 in `mcts2/g001` and
454,494 in `mcts2/g000`). On `g001/test` (`mcts4/g000`'s games), `g001` strongly improved over
`g000` (policy CE `1.8038 → 1.6945`, top-1 `60.3% → 64.2%`, value LL `0.2952 → 0.2667`), while
regressing slightly off-distribution on `g000/test` (value LL `0.2039 → 0.2102`, policy CE
`2.1870 → 2.2470`) and `mixed/test` (`start_plies = 46`, value LL `0.2283 → 0.2501`).

Conclusion: `window = 3` removes `mcts2/g001`'s collapse, but `mcts-v2`'s linear value head and
`start_plies = 0` self-play narrowing cap single-generation gains near ~`+18 nElo`. The next run
moves to `mcts-v3` (NNUE value head) with mixed starts (`start_plies > 0`).

## 2026-12-16: what value head should `mcts-v3` use?

An exact-integer SIMD NNUE (`16`-dim line embeddings summed over the 36 scoring lines + 19 gain
summaries + 12 `pattern-gain-v2` ranking features + 3 clamped margin bands `±16/±48/±128` →
`64 → 32 → 1` SCReLU with per-ply `b1` bias + non-negative linear margin skip, 35.9k value weights,
61,001 total with `mcts-v2`'s policy). Offline probes on the RX 6800 XT GPU (`build/mcts-v3-probe/`)
compared linear `mcts-v2`, a gain-layer residual, feature MLPs, and line-embedding NNUEs on `mcts3`
and on the union of `mcts3` and mixed-start games (`mixed`), against the 461k-parameter 6-block CNN
from 2026-12-15 (`build/mcts-capacity/`):

- **Trained on `mcts3` alone:** `mcts-v2` linear scored `0.2044` value log loss on `mcts3/test` and
  `0.2431` OOD on `mixed/test`; the 461k CNN scored `0.2012`; `mcts-v3` (`nnue16-64x32-screlu`)
  scored **`0.1971`** on `mcts3/test` (ECE `0.0038` vs `mcts4/g000`'s `0.0051`) and **`0.1659`** OOD
  on `mixed/test`.
- **Trained on `mcts3 + mixed` union:** `mcts-v2` linear degraded to `0.2152` on `mcts3/test` and
  `0.1237` on `mixed/test`; the 461k CNN scored `0.2211` / `0.1108`; `mcts-v3` scored **`0.2016`** /
  **`0.0948`**, removing the mixed-distribution degradation that limited linear value heads.
- **Ablations:** adding the 12 `pattern-gain-v2` ranking features improved `mcts3/test` by `~0.003`;
  SCReLU (`clamp(x, 0, 1)^2`) slightly beat ReLU and avoids float `tanh`/`exp`; `emb_dim = 16` with
  `64 × 32` beat `8`/`32 × 16` and matched `32`; clamping the MLP's margin inputs (`±16, ±48, ±128`)
  and adding a non-negative linear skip keeps extreme handicaps (`±500` to `±1000` half-points)
  strictly monotonic.
- **Exact fixed-point quantization (`int16`/`int32`):** folding standardization and `ply_emb → 64`
  into `w1_board` and `b1_ply` with scales `Q_EMB = 2^10`, `Q_W1L = 2^9`, `Q_W1B = 2^12`,
  `Q_H1 = 2^12`, `Q_A = 2^8`, `Q_W2 = Q_W3 = 2^10` produced 0 clipped weights and `+0.000009` log
  loss delta (`0.197339 → 0.197348`) with compile-time proven `int32` overflow safety.
- **Native speed (release build, 1,000 reference positions):** `poe2_mcts_infer` runs `mcts-v3` in
  `309 ns/pos` (`3.24M pos/s`) vs `204 ns/pos` for `mcts-v2` (`+105 ns/pos`), ~7% of a 1,560 ns PUCT
  simulation, with zero impact on `mcts-v0`–`mcts-v2` (`mcts-v1` `194 ns/pos`, `mcts-v2` `204 ns/pos`).

Conclusion: `mcts-v3` removes the value bottleneck at ~1.5× raw inference cost (~7% PUCT search
overhead) while keeping exact cross-platform integer determinism (AVX2, SSE4.1, WASM `simd128`,
portable C++, Python). Production training and gating wait for the next MCTS training run.

## 2026-12-16: which PUCT constants should `poe2_mcts` search with?

A first-play reduction of 0.2, with `c` kept at 1. Each setting played 0.21.0's defaults (`--puct 1
--first-play-reduction 0`), both 0.21.0's `poe2_mcts` with `mcts4/g000` unless named, at 100 ms a
move on shuffled `development-v3` at 7 points, one thread each and 6 workers. The screen played 400
games a setting on the same openings (seed 20261216), the checks other openings (seed 20261217);
nElo and the 95% confidence sequence are the runner's (`build/mcts-puct-screen/`, `summary.md`):

- **Official `mcts-gate` (one thread, shuffled `holdout-v3`, 7 points):** `000386-94dd6ac7ceb7`
  (reduction 0.2) vs `000385-d0789f1e4f1c` (0.21.0): 168-141-123, 53.1% (95% confidence sequence
  50.2% to 56.2%, nElo +55, LLR 3.000, `accept_alt`), 432 games (216 pairs: 2-11-166-32-5).
- **Against minimax** (`poe2_minimax` of the same build, its built-in `run2/g000`, one thread each,
  `development-v3` seed 1, 200 games): 109-55-36, 63.5% (55.9% to 70.7%, nElo +142); 0.21.0's MCTS
  scored 62.0% on the same openings (108-60-32), as it did against the minimax of its own work tree
  (62.5%). For interest, the new default also scored 65.8% against minimax with `run1/g002`, 89.8%
  against minimax with `run1/g000`, 58.0% against 0.20.0's MCTS (a tree), 60.0% against 0.18.0's
  (a tree with `mcts2/g000`), and 76.0% against UCB1 with random playouts (200 games each, the same
  openings).
- **`c` without a reduction:** 0.5 48.0%, 0.7 49.4%, 1.4 50.2%, and 2 48.8%; the defaults against
  themselves 50.2%.
- **The reduction at `c` 1:** 0.05 51.2%, 0.1 51.8% (+36 nElo), 0.2 53.0% (+56, 50.2% to 56.0%),
  0.3 53.6% (+58), 0.4 54.0% (+62, 50.5% to 57.6%), 0.5 53.2%, 0.6 52.5%, 0.8 49.5%, and 1 45.8%;
  fitted curves peak at 0.36 to 0.39.
- **`c` at reduction 0.4:** 0.8 51.4%, 1.25 54.6% (+80), 1.5 53.2%, and 2 53.2%. Head to head (400
  games), 1.25 against 1 scored 49.1% and reduction 0.4 against 0.3 50.5%, so `c` stays 1.
- **With `mcts2/g000` on both sides** (200 games): reduction 0.1 53.0%, 0.2 52.0% (+31), 0.3 37.2%,
  and 0.4 25.5% (34-132-34, −276 nElo). The reduction keeps a search on the moves the net prefers,
  and `mcts2/g000`'s priors are worse (top-move agreement 0.23 on its test data, `mcts4/g000`'s 0.57
  on its own): on the position of `wasm/tests/mcts_net_searches.txt`, 20,000 visits reach depth 18.6
  at 0.4 where they reach 7.5 without it (19.3 and 14.5 with `mcts4/g000`), and Player 1's win rate
  becomes 0.80 where it was 0.69.
- **Reduction 0.4's other checks:** 52.6% on the other openings (400 games, +48), 52.5% on four
  threads each (200 games, 2 workers), and 52.0% at 500 ms a move (200 games).
- **Reduction 0.2's checks:** 52.6% on the other openings (400 games, +49, 49.8% to 55.7%), 51.2% on
  four threads each, 50.5% at 500 ms a move (200 games each), and 52.0% with `mcts2/g000`.

The bar, set before the checks: at least +40 nElo with the confidence sequence above 50% in the
screen, and at least 49.5% on four threads and with `mcts2/g000` or at 500 ms. Reduction 0.4 met it
but for `mcts2/g000`; 0.2 met all of it, keeps most of 0.4's gain with `mcts4/g000`, and stays below
the collapse that begins near 0.3 with `mcts2/g000`. Self-play still searches with no reduction
unless given one, so the MCTS recipes' commands mean what they meant.

The reduction changes simulations a second only through the search's shape: one thread ran 0.554
and 0.746 million after `d4 c3` and after 10 stones where it ran 0.590 and 0.730 without it (0.94
and 1.02 times; four threads 0.98 and 1.00 times; medians of 7 alternating one-second searches of
0.21.0's build). Its simulations go deeper (after `d4 c3`, 500,000 of them averaged 34 moves where
they averaged 24), so each takes more selections, and more of them end on a position the graph
already holds instead of asking the net.

## 2026-12-16: does 0.21.0 search as fast as 0.20.0?

Minimax and random playouts, yes; PUCT runs on a transposition graph (above) and searches 0.67 to
0.72 of 0.20.0's simulations a second on one thread in Chromium and Firefox (0.52 in WebKit) and
0.56 to 0.63 on four threads across all three browsers. Because PUCT's shared-table thread
operations changed, 0.21.0 was timed in Chromium 151, Firefox 153 (Mozilla build), and WebKit 26.5
(`docs/releasing.md`, Speed), in 1 s searches on new engines after `d4 c3` and after 10 stones
(`a1 g7 d4 b6 f2 c3 e5 d2 d6 b4`), from the released 0.20.0 package and 0.21.0's built at 9902724
(11 rounds each with 0.20.0 timed first and then second in Chromium and WebKit; alternating 9-round
sessions in Firefox 153, four for minimax and two each for MCTS):

- **Minimax, one thread:** Chromium 1.000 and 1.003, then 0.996 and 0.996 (`5.04M`–`5.06M`);
  WebKit 0.994 and 0.991, then 0.997 and 1.002 (`5.06M`–`5.12M`); Firefox 153 1.010 and 1.002
  (`5.08M` and `5.06M`).
- **Random playouts, one thread:** Chromium 1.001 and 1.000, then 1.002 and 1.000 (`1.33M` and
  `1.40M`); WebKit 1.003 and 1.000, then 1.002 and 1.000 (`1.34M` and `1.40M`); Firefox 153 1.001
  and 1.000 (`1.32M` and `1.40M`).
- **PUCT with the built-in `mcts4/g000`, one thread:** Chromium 0.717 and 0.690, then 0.708 and
  0.685 (`0.41M` and `0.49M`); Firefox 153 0.695 and 0.665 (`0.41M` and `0.49M`); WebKit 0.518 and
  0.518, then 0.517 and 0.522 (`0.30M` and `0.37M`).
- **PUCT with the built-in `mcts4/g000`, four threads:** Chromium 0.627 and 0.609, then 0.629 and
  0.623 (`0.87M` and `1.02M`–`1.04M`, 2.1x one thread); WebKit 0.600 and 0.580, then 0.596 and 0.585
  (`0.77M` and `0.90M`, 2.5x one thread); Firefox 153 0.585 and 0.561 (`0.80M` and `0.93M`, 1.9x one
  thread).
- **PUCT with `mcts2/g000` given as `net`, one thread:** Chromium 0.686 and 0.696, then 0.685 and
  0.691 (`0.50M` and `0.51M`–`0.52M`); Firefox 153 0.678 and 0.673 (`0.51M` and `0.51M`); WebKit
  0.536 and 0.528, then 0.534 and 0.528 (`0.39M` and `0.38M`).

In the package minimax returns what 0.20.0 returns (all four option sets of
`build/release-0.21.0/same.mjs` agreed), random playouts return what 0.20.0 returns, and the
browser checks (`check`, `mcts`, and `stop`, plain and isolated) passed in Chromium 151, Firefox,
and WebKit 26.5 (18 of 18). Native `make full-check` (417 debug and 417 release tests, format-check,
82 clang-tidy files), `make exact-stress` (1,500 games each on 1 and 4 threads, 0 failures),
`make training-test` (253 OK, 1 skipped), and `make release-package` (`wasm_smoke` and
`wasm_engine_instructions`) all passed. Scripts and logs are in `build/release-0.21.0/`.

## 2026-12-16: does PUCT play better on a graph of positions?

Yes, by about as much on four threads as on one, and after optimizing selection, backup, and
threading it runs 0.58 to 0.74 of 0.20.0's simulations a second across 1 to 8 threads (matching
0.20.0's thread scaling). PUCT that keeps one node for each position, however many orders of moves
reach it, against 0.20.0's tree, both with the built-in `mcts4/g000`, at 100 ms a move on shuffled
`development-v3` openings at 7 points (the working tree of 2026-12-16 on 2d99ce3,
`build/mcts-dag-step3/` and `build/mcts-opt/`):

- **Official `mcts-gate` (one thread, shuffled `holdout-v3`, 7 points):** `000382-f180a1ee5577`
  vs `000380-c35077de9898` (0.20.0): 88-56-50, 58.2% (95% confidence sequence 53.6% to 63.9%, nElo
  +127, LLR 2.946, `accept_alt`), 194 games (97 pairs: 0-2-68-20-7).
- **One thread (`development-v3`):** 175-107-118, 58.5% (95% confidence sequence 55.0% to 62.4%,
  nElo +124, the GSPRT accepting the alternative), 400 games, seed 2; after the speed pass,
  86-55-59, 57.8% (53.0% to 63.0%, nElo +118), 200 games, seed 2. The prototype of the same design
  (`build/mcts-dag-proto/`) scored 58.6% on the same openings; proving finished positions on top of
  it added nothing (50.1% against it in 400 games, `build/mcts-dag-step2/`).
- **Four threads each:** 89-59-52, 57.5% (53.1% to 62.5%, nElo +125), 200 games, seed 1 (before the
  speed pass: 91-64-45, 56.8%, nElo +118).
- **Four threads against one, both on the graph:** 77-70-53, 51.7% (47.9% to 56.5%, nElo +33),
  200 games, seed 1. Four threads run 1.5 to 1.8 times one thread's simulations; PUCT's tree, at 2.7
  times, scored 53.2% against one on `holdout-v2` at 5.5 points (2026-12-13).
- **Against minimax** (`poe2_minimax` of the same tree, its built-in net, one thread each): 112-62-26,
  62.5% (55.1% to 70.1%, nElo +129), 200 games, seed 1. On the same openings 0.20.0 scored 57.8% and
  the prototype 62.0%.

The graph follows Czech, Korus, and Kersting (2021), "Improving AlphaZero Using Monte-Carlo Graph
Search": an edge keeps its share of its child's results, a node's sum is its own evaluations plus
what its edges' shares give it, and a selection that reads an edge whose child other lines changed
brings the edge and its parent up to date first ([mcts.md](mcts.md#puct)). Turned and mirrored
positions are not merged.

Simulations a second of the release build, 1 s searches on a new engine against 7 points, the
default 256 MiB (plus 64 MiB on one thread), medians of 5 with the builds alternating, after
`d4 c3` and after 10 stones (`a1 g7 d4 b6 f2 c3 e5 d2 d6 b4`):

| | 0.20.0's tree | initial graph | optimized graph |
|---|---:|---:|---:|
| one thread (64 MiB) | 0.87M, 1.08M | 0.52M, 0.63M | 0.63M, 0.80M |
| one thread (256 MiB) | 0.85M, 1.09M | 0.49M, 0.62M | 0.59M, 0.73M |
| two threads | 1.12M, 1.42M | 0.68M, 0.81M | 0.76M, 0.90M |
| four threads | 1.69M, 2.05M | 0.87M, 0.91M | 1.11M, 1.36M |
| eight threads | 2.13M, 2.34M | 0.89M, 0.84M | 1.23M, 1.60M |
| UCB1, random playouts | 1.68M, 1.87M | 1.67M, 1.86M | 1.67M, 1.86M |

UCB1's code is untouched (the same instructions in both builds but for the search object's member
offsets) and returns the same results, and its rounds overlapped. In Node 24 the browser package
ran 0.71 and 0.69 of 0.20.0's one thread (`421k` and `500k` after `d4 c3` and the 10 stones
`a1 g7 d4 b6 f2 c3 e5 d2 d6 b4`) and 0.61 and 0.61 of its four (`859k` and `1,049k`, up 24% and
35% from the initial graph's `694k` and `780k`), with a new engine's first search 0.97 to 0.98 of a
later one's speed. With four threads it needs 22 MiB with `hashMb: 16` and 70 MiB with 64, within
what `index.mjs` makes (38 and 86 MiB), and for 203 openings of `holdout-v3` it returned the native
engine's best move, principal variation, and win rate.

What drove the recovery (+18–26% on 1T, +27–90% on 4T/8T, +24–35% on WASM 4T):

- **One thread:** 99.0–99.3% of the 46–63M shared-edge syncs changed nothing, and 77–86% of them
  were on two-parent nodes. Storing `synced_visits` (replacing the unused `child_edges` prefetch
  hint), tracking a node's second parent so a backup pushes dirty marks only when needed, keeping a
  49-bit `sync_mask` in each edge slice's header to skip scanning clean edges, keeping a contiguous
  `visited_prefix` per node, moving shared-edge division out of line so Clang stops if-converting
  `vdivsd` onto unshared backup paths, breaking early by `children` in `mark_reached` and `relink`,
  and prefetching `rebuild_table` and `relink` cut 400k-node instructions from 12.15B to 7.94B
  (fewer than 0.20.0's 8.25B).
- **Threads:** Replacing `double` win sums with fixed-point 64-bit integers (`2^30` scale, single
  `lock xadd` / `i64.atomic.rmw.add` instead of `cmpxchg` loops), counting visits once on the way
  down (virtual loss without separate in-flight bits, using `root.visits` in place of `started_`),
  using single-try CAS on root and shared edges (reconciling the <= 49 root edges before pruning
  and at search end), carrying `child_win` up in registers, caching root shape, and skipping
  unchanged shared edges via `synced_visits` lifted 8-thread speed from 0.89M / 0.84M to 1.23M /
  1.60M (2.08–2.18x one thread, matching 0.20.0's 2.15x on 10 stones).

So the graph is clearly the stronger search on both one and four threads while retaining 0.66–0.74
of the tree's single-thread speed and its full multi-thread scaling.

## 2026-12-15: does 0.20.0 search as fast as 0.19.0?

Yes in Chromium, the one browser this release was timed in (`docs/releasing.md`, Speed; Firefox and
WebKit are next due at the fifth release after 0.19.0). 0.20.0's speed as a share of 0.19.0's in
Chromium 151, in 1 s searches on new engines after `d4 c3` and after 10 stones, 11 rounds, from the
released 0.19.0 package and 0.20.0's from `make release-verify` at 4d3e6c1, with 0.19.0 timed first
and then second:

- **Minimax, one thread:** 1.006 and 1.003, then 0.992 and 1.000.
- **Random playouts:** 1.001 and 1.000, then 0.999 and 1.000.
- **PUCT with the built-in `mcts4/g000`:** 1.002 and 0.999, then 0.998 and 1.004.
- **PUCT with `mcts2/g000` given as `net`:** 1.002 and 1.000, then 0.999 and 1.002.

The harness prints MCTS's speeds with two decimals (0.58M, say), so these are ratios of the means of
the 11 rounds. No search code changed, only the check of `multiPv`. In the package minimax returns
what 0.19.0 returns (four sets of options of `build/release-0.20.0/same.mjs`), and the smoke test's
fixed MCTS searches are 0.19.0's. `make release-verify` took 4 minutes 18 seconds, where 0.19.0's
took 12, after the checks were parallelized and their slowest debug tests made smaller.

## 2026-12-15: does 0.19.0 search as fast as 0.18.0?

Minimax and random playouts, yes; MCTS with a net of the earlier design, yes apart from 0.4% in
Chromium. 0.19.0's speed as a share of 0.18.0's, in 1 s searches on new engines after `d4 c3` and
after 10 stones, from the released 0.18.0 package and 0.19.0's from `make release-verify` at
20c31dd:

- **Minimax, one thread:** Chromium 151 (11 rounds) 1.000 and 0.994 with 0.18.0 timed first, 0.996
  and 0.992 second; WebKit 26.5 1.022 and 1.006 first, 1.000 and 0.988 second; Firefox 153 (Mozilla
  build, 8 sessions of each) 1.004 and 1.002; Firefox 162 (4 sessions, which ranged 2.5% apart)
  0.993 and 0.993; Node 24 0.99 to 1.01. In the package minimax returns what 0.18.0 returns (four
  sets of options of `build/release-0.19.0/same.mjs`).
- **Random playouts:** 1.000 to 1.015 in Chromium, WebKit, Firefox 153, and Node.
- **PUCT with `mcts2/g000`**, 0.18.0's built-in net, which 0.19.0 runs when it is given as `net`:
  level in WebKit (0.997 to 1.005), Firefox 153 (0.997 and 1.009), Node (0.995 to 1.004), and
  natively (0.993 to 1.003), and 0.995 to 0.999 in Chromium in 8 of 8 comparisons, where 0.18.0
  against a copy of itself in the same runs gave 0.999 to 1.001. With the net given to both
  packages, so that both load it the same way, 0.19.0 ran 0.995 to 1.000 of 0.18.0's. The cause was
  not looked for: the search code is the same, and the net's evaluation now dispatches on its design
  among three variants, which natively costs nothing measurable. The owner chose to release with
  it. Given that net, the package returns what 0.18.0 returned at 20,000 visits (win rate, visits,
  principal variation, and progress reports), apart from the depth's two decimals.

The new built-in net, `mcts4/g000`, runs 0.58M to 0.60M simulations a second after `d4 c3` in the
browsers and Node, 0.80 of `mcts2/g000`'s, and 0.71M to 0.73M after 10 stones, 0.95 to 0.99 of
it; natively 0.85M and 1.08M against 1.11M and 1.15M. Four threads with it ran 1.39M and 1.66M in
Chromium and 1.28M and 1.57M in WebKit. Its policy concentrates the search: after `d4 a1 c4`,
20,000 simulations reach an average depth of 5.60 against `mcts2/g000`'s 3.24, and for 202
openings of `holdout-v3` (every 20th) the package in Node returned the native engine's best move,
principal variation, and win rate every time. An MCTS engine with it needs no more memory than with
`mcts2/g000` (19 MiB with `hashMb: 16`, 68 MiB with the default 64, 22 MiB on 4 threads with 16),
within what `index.mjs` makes (32, 80, and 38 MiB).

The release checks passed: native debug and release tests, the exactness check on one and four
threads, the training tests, the package's smoke test, CI's check job in the local container, the
browsers' checks, MCTS task, and stop job (Chromium, Firefox, WebKit, isolated and not, at 5.5
points, which the harness's expectations name), the Vite site that imports every net, and Firefox
162 on 256 threads. The scripts and results are in `build/release-0.19.0/`.

## 2026-12-15: is MCTS's net at its capacity, and does a policy of line patterns lift it?

Its policy was, and line patterns lift it. Design `mcts-v1`'s policy (84 weights: a square class
and two gain weights in each phase) is far short of what `mcts3/g000`'s games can teach; its value
is not, on positions like those games'. Design `mcts-v2` adds to the policy one weight per phase for
each line pattern with an empty square marked, and `mcts4/g000`, trained on exactly
`mcts3/g000`'s games, won its gate against `mcts2/g000` with 58.3% where `mcts3/g000` had 54.0%,
and beat `mcts3/g000` with 57.7% in a direct match.

**The probe.** Models were fitted by hand on the train split of `mcts3/g000`'s corpus (341,625
positions, `mcts2/g000`'s games at 4 to 10 points with 12 temperature plies) and measured on its
test split and on the test split of a different corpus, `mcts2/g000`'s games from mixed starts at
5.5 points (`build/mcts-pipeline/v1/start/`, the 2026-12-11 entry's C), with the trainer's
count-weighted losses. The rules were set before the fits: the net is at capacity if no model beats
it by 0.025 in policy cross-entropy and 0.005 in value log loss on `mcts3`'s test positions, and
short of it at 0.05 or 0.01, if the model fits the train split no better than the test split.

- `m0`: `mcts-v1`'s policy refitted (84 weights), and `mcts3/g000` itself.
- `m1`: plus one weight for each marked line pattern at the line knots 0, 28, and 49, interpolated
  by ply, summed over the lines through the square (3 × 3,573).
- `m1p`: the same with one weight per phase (7 × 3,573), which needs no interpolation.
- `cnn`: a residual convolutional net of 6 blocks of 64 channels with a policy and a value head
  (461,111 weights), trained 20 epochs, still improving at the last: a ceiling, not a candidate.

Policy cross-entropy and top-move agreement on the test splits (the visits' own entropy is 1.814
and 1.799):

| Model | `mcts3` test | Mixed starts | Top move, `mcts3` | Top move, mixed |
|---|---:|---:|---:|---:|
| `mcts3/g000` (`mcts-v1`) | 2.4165 | 2.2290 | 40.7% | 50.6% |
| `m0` refitted | 2.4164 | 2.2295 | 40.7% | 50.3% |
| `m1` | 2.1922 | 2.1625 | 57.9% | 53.4% |
| `m1p` | 2.1868 | 2.1748 | 56.7% | 51.7% |
| `cnn` | 1.9985 | 1.9735 | 60.7% | 54.6% |

The line patterns take 0.23 off the policy's loss, more than four times the threshold, with train
and test losses alike (2.158 and 2.187 for `m1p`); the conv net takes 0.42. On a quarter and half
of the train split `m1p` reached 2.1910 and 2.1886, so 10,000 games are enough for it. The values,
in log loss on the same splits:

| Model | `mcts3` test | Mixed starts |
|---|---:|---:|
| `mcts3/g000` | 0.2044 | 0.2431 |
| `cnn`, on `mcts3`'s games | 0.2012 | 0.1264 |
| `mcts-v1` refitted on both corpora | 0.2152 | 0.1237 |

So the value is not short on positions like its own games, but it carries poorly to others, where
the conv net trained on `mcts3`'s games alone does as well as `mcts-v1` refitted on both. Most of
`mcts-v1`'s loss there is on a few positions far from even, where its value is linear in the margin
(a second opinion, Gemini 4 Neon, counted 505 test positions holding 43.5% of it).

**Per phase or interpolated.** The rule set before the probe made `m1p` the design if it came
within 0.01 of `m1` on `mcts3`'s test positions, being simpler and faster to evaluate; it was
0.005 better. `m1` was 0.012 better from mixed starts, which the second opinion took as reason to
prefer it. Fitted on both corpora together, `m1p` was better on both (2.2003 and 2.1010 against
2.2054 and 2.1037), and fitted on the mixed starts alone too (2.2399 and 2.1006 against 2.2441 and
2.1056): `m1`'s advantage is in carrying narrow games to other positions, and `m1p`'s capacity wins
once the games are varied. `mcts-v2` is `m1p` ([mcts.md](mcts.md#mcts-v2)).

**The engine and the trainer.** A net of `mcts-v2` evaluates a position in 199 ns where one of
`mcts-v1` takes 152 (the reference nets, release build). Adding each line's weights to its empty
squares took 240 ns, and adding them to every square without a branch, which the second opinion
suggested, 270; gathering each legal square's three or four weights after the scan is what
`mcts-v2` does. Nets trained alike for 100 iterations searched 0.91 to 1.03 times the simulations
a second of `mcts-v1`'s from the empty board to 10 stones and 0.79 after 20 (1 s searches, medians
of 7), where the two nets' trees differ too. `mcts-v1`'s nets return the same searches as before
and 0.993 to 1.003 of 637c275's simulations a second. The trainer's lookup of the policy weights
(`embedding_bag`) spent 3 s of each step in its backward pass on the CPU; a sparse matrix product
does the same in 0.09 s, so a fit of `mcts-v2` takes about as long as one of `mcts-v1`. Fits of
`mcts-v2` continued to 2,000 iterations lowered the validation policy loss only 0.0006 below its
value at 500, the recipes' setting, and the value loss 0.003 (L2 1e-6) and 0.006 (1e-7) below it.

**The run.** `mcts4` is `mcts3` with design `mcts-v2`: same parent, seed, and settings, so its
self-play replayed `mcts3/g000`'s games and its corpus and features are byte for byte
`mcts3`'s. The net's validation policy loss is 2.155 where `mcts3/g000`'s is 2.385, its value
0.2136 where `mcts3/g000`'s is 0.2145.

| Match (100 ms a move, 7 points, `holdout-v3`) | Games | Score | 95% interval |
|---|---:|---:|---:|
| `mcts3/g000` against `mcts2/g000` (its gate) | 534 | 54.0% | 49.8–58.4% |
| `mcts4/g000` against `mcts2/g000` (its gate) | 264 | 58.3% | 51.7–64.6% |
| `mcts4/g000` against `mcts3/g000` | 222 | 57.7% | 52.7–62.8% |
| `mcts3/g000` against minimax with `run2/g000` | 200 | 53.2% | 45.0–60.9% |
| `mcts4/g000` against minimax with `run2/g000` | 200 | 59.8% | 51.3–67.4% |

The gates stopped at their sequential bound, and the direct match ran at the gate's settings to
the same bound (+113 normalized Elo estimated). Both matches against minimax played the same 100
openings (seed 1) with both sides swapped, `mcts3/g000`'s on 0.18.0's build and `mcts4/g000`'s on
the run's (a428ce2), where minimax is the same; none of these three matches is in the ledger.

**The last fits**, which finished after the release of `mcts4/g000`, change none of this. `m1` and
`m1p` fitted for 2,000 iterations chose L2 1e-7 by validation and were 0.0005 better on `mcts3`'s
test positions (2.1914 and 2.1863) but 0.054 and 0.046 worse from mixed starts (2.2169 and 2.2207),
so the recipes' 500 iterations at 1e-6 carry better to other positions. The conv net trained on
both corpora has the lowest value loss from mixed starts (0.1108) but a higher one on `mcts3`'s
(0.2211, where trained on `mcts3`'s games alone it has 0.2012), with its train loss at 0.153: in 20
epochs its value overfits the games' results, so it bounds the value less tightly than the policy.
Trained on the mixed starts alone it did worse from mixed starts than trained on `mcts3`'s games, in
policy and value (2.0241 and 0.1432 against 1.9735 and 0.1264), where `m1p` did better (2.1006
against 2.1748).

Conclusion: at 10,000 games the policy was the net's limit, and `mcts-v2` lifts it. Against
minimax with its built-in net at 100 ms a move, `mcts4/g000` is the first MCTS whose interval lies
above even, though 200 games only just show it (`mcts2/g000` scored 56.0%, 48.6–63.9%, at 5.5
points on `holdout-v2`, and `mcts3/g000` 53.2%). The value is the next limit, not on the positions
of the net's own games but away from them, where `mcts-v1`'s value narrows (the 2026-12-11 entry)
and a richer value trained on the same games did as well as `mcts-v1` trained on varied ones. The
next candidates are varied data for `mcts-v2`, which kept `mcts-v1`'s value from narrowing, and a
value that does not grow linearly with the margin. The scripts and results are in
`build/mcts-capacity/` (the probe), `build/mcts-v2/` (timing and fits), and `build/mcts4/`
(matches).

## 2026-12-15: do the v3 books tell engines apart as fast as the v2 books?

Yes, as far as 4,000 games can tell: in normalized Elo the v2 and v3 books separate two engines
2.2 and 2.5 times as strongly as the rule-generated books, so a gate on either needs about a fifth
of the games for the same certainty. The v3 books get there with fewer pairs won twice and many
pairs of a win and a draw, which draws at 7 points allow. Their plausible openings are quieter than
their random ones but not measurably slower. This answers the question the 2026-12-14 entry on the
v3 books left open.

The same two engines played each generation's development book: minimax 0.18.0 (build
`000355-1f897d41aea9`) with `run2/g000` against itself with `run1/g002`, the net `run2/g000`
replaced, at 600,000 nodes a move (about 100 ms), 4,000 games in 2,000 side-swapped pairs, each on
a different opening, nothing in the ledger. A fixed node count makes each game the same whatever
the machine's load. Minimax plays the same moves at every handicap, so the rule-generated book at
5.5 and at 7 points is the same 4,000 games scored to each.

| | `development.txt`, 5.5 | `development.txt`, 7 | `development-v2`, 5.5 | `development-v3`, 7 |
|---|---:|---:|---:|---:|
| Pairs won twice by one net | 6.8% | 3.6% | 27.1% | 12.8% |
| Pairs of a win and a draw | — | 7.0% | — | 31.4% |
| Pairs of a win each | 93.2% | 88.2% | 73.0% | 50.4% |
| Pairs of two draws | — | 1.1% | — | 5.3% |
| First player's wins and draws | 63.9% | 54.1%, 4.6% | 51.7% | 42.0%, 21.0% |
| First player's score | 63.9% | 56.4% | 51.7% | 52.5% |
| `run2/g000`'s score | 51.4% | 51.2% | 56.1% | 56.0% |
| Normalized Elo (95% interval, bootstrap of pairs) | 27 (16–36) | 25 (14–35) | 60 (49–70) | 67 (57–78) |
| First player's final lead after the handicap, mean ± sd, points | +3.0 ± 8.7 | +1.5 ± 8.7 | +0.0 ± 2.3 | +0.1 ± 1.8 |
| Games ending within 1 point of even | 9% | 15% | 33% | 61% |

A pair of a win and a draw is 1.5 to 0.5, half as far from even as a pair won twice, so counting
it as half, 28.5% of the v3 book's pairs were decided against 27.1% of the v2 book's. The v3 book's
normalized Elo exceeds the v2 book's by 7 (95% interval -8 to +22), no difference at this size. The
games a gate needs for the same certainty go as the inverse square of the normalized Elo: 20 on the
v2 book and 16 on the v3 book for every 100 on the rule-generated book at 5.5 points. Moving that
book to 7 points does not help (116): its openings stay lopsided, and only the mean lead moves.

Within `development-v3`, by the source of the opening:

| | plausible, 829 pairs | random, 1,138 pairs |
|---|---:|---:|
| Pairs won twice | 11.3% | 13.7% |
| Pairs of a win and a draw | 31.4% | 31.2% |
| Pairs of two draws | 8.0% | 3.3% |
| Games drawn | 23.6% | 18.9% |
| Final lead's sd, points | 1.6 | 2.0 |
| Normalized Elo | 59 | 70 |

The random openings' lead is 11 normalized Elo (-11 to +32), so the plausible openings cost a gate
at most a modest share of its speed, and possibly none.

Conclusion: the v3 books keep the v2 books' gain over the rule-generated ones, and the gates'
alternative of 20 normalized Elo is about the same real difference on both. The 2026-11-18 entry
found the v2 book at 2.0 to 2.1 times the rule-generated book's normalized Elo with two other
pairs of engines; this pair gave 2.2. It is one pair of engines that differ by net, at a fixed node
count; engines that differ by search may separate differently. The script, runs, and analysis
(`analyze.py`, `results.json`) are in `build/book-compare/`.

## 2026-12-15: does 0.18.0 search as fast as 0.17.1?

Yes, both engines. Minimax searches the same positions at every handicap, with scores 3 half-points lower at 7 points, and one thread runs 0.17.1's positions a second. 0.18.0's speed as a share of 0.17.1's, in 1 s searches on new engines after `d4 c3` and after 10 stones, from the released packages (0.18.0's from `make release-verify` at 22ffe96; the package built at 35ce607 has the same bytes):

- **Chromium 151** (11 rounds): 1.007 and 1.002 with 0.17.1 timed first, 0.990 and 1.008 with it second.
- **WebKit 26.5** (11 rounds): 1.007 and 1.007 first, 0.998 and 1.002 second.
- **Firefox 153** (Mozilla build, 8 sessions of each): 0.994 and 1.001. **Firefox 162** (4 sessions): 1.017 and 1.017, from two sessions of each 2 to 3% apart and two level.
- **Node 24**: 1.00 to 1.02 with 0.17.1 first, 0.99 to 1.00 second (medians of 5, four positions).
- **Natively**, against 0.17.1's engine build (554f65f), to depth 9 and 10 from four positions (7 runs each, a new process a search): the same node counts, and 1.000 to 1.015 of its speed.

MCTS at 5.5 points (`handicapHalfPoints: 11`, `handicap 11` natively) runs as 0.17.1 does: with the net on one thread 0.996 to 1.004 of its simulations a second in Chromium and WebKit, 0.998 to 1.000 in Node, and 0.998 to 1.001 natively; with random playouts within 1%, and on four threads within 1.5%. At 7 points, the default, it searches a different tree, and its speed differs by position: 0.97 to 1.08 in the browsers and Node, and natively 0.93 (after 6 stones) to 1.09 (after `d4 c3`). So the difference is the handicap's, not the code's.

At 5.5 points the package returns what 0.17.1 returned (the comparison of `build/release-0.18.0/same.mjs`, four sets of options), and the browser checks pass in Chromium, Firefox, and WebKit, isolated and not, and in Firefox 162 on 256 threads. At 7 points MCTS's results in the package, with its net and with random playouts, are the native engine's at 7 points. The scripts and results are in `build/release-0.18.0/`.

## 2026-12-14: which openings are even at 7 points, and are plausible lines better candidates?

The game moved to 7 points, and the v2 books were balanced for 5.5 with a correction fitted on
v0.3.2's timed matches with `run1/g002`, so the gates needed new books. The owner chose
candidates half from random lines, as before, and half from plausible lines, moves an engine might
play: at each ply every distinct move searched for 10,000 nodes, and one drawn from the best 4
within 2 points of the best. Quotas are kept by length and source, and the window stays 2 points
([evaluation.md](evaluation.md#balanced-books)).

**Plausible positions are few early.** At 4 plies the plausible lines reach only 113 distinct
positions before 1,000 lines in a row add none; from 6 plies on they reached the 500 a length the
fit asked for, and the 876 to 964 a length the two books searched.

**The fit.** Minimax at 1e83a01 (0.17.1's search, `run2/g000`) played itself to 7 points at
600,000 nodes a move on 6,315 candidates (`generate-candidates`, seed 20261214): the 315 2-ply
openings and 1,000 lines a length from 4 to 14 plies, half of each source (at 4 plies 113 plausible
and 887 random). A fixed node count was chosen over 100 ms a move so that the games do not depend on
the machine's load; with it the two games of a pair are the same game. Leads are the first
player's final lead after 7 points, one game an opening:

| Plies | Source | Openings | Mean lead | First player wins | Draws |
|---|---|---:|---:|---:|---:|
| 2 | every opening | 315 | +0.39 | 49.5% | 12.7% |
| 4 | plausible | 113 | +1.12 | 58.4% | 23.9% |
| 4 | random | 887 | +0.78 | 53.8% | 4.6% |
| 6 | plausible | 500 | +1.08 | 58.6% | 17.0% |
| 6 | random | 500 | +0.28 | 46.4% | 6.0% |
| 8 | plausible | 500 | +0.81 | 54.2% | 19.2% |
| 8 | random | 500 | +1.36 | 53.2% | 3.6% |
| 10 | plausible | 500 | +0.50 | 48.2% | 22.0% |
| 10 | random | 500 | +0.92 | 51.4% | 3.2% |
| 12 | plausible | 500 | +0.48 | 49.4% | 19.8% |
| 12 | random | 500 | +1.26 | 51.0% | 3.2% |
| 14 | plausible | 500 | +0.34 | 45.0% | 20.8% |
| 14 | random | 500 | +1.82 | 52.4% | 3.0% |

**The search no longer over-rates the first player.** `fit-balance` at 200,000 nodes gave
intercepts within 0.31 points of 0 and slopes 0.90 to 0.97 at every length, where v2's intercepts
were -3.1 to -2.3 points at 2 to 6 plies. On held-out openings the corrected prediction's bias was
+0.06 points (standard error 0.03, residual spread 1.43 points), the window kept 42.7% of them, and
the first player scored 53.5% on those (41.6% wins, 23.8% draws).

**By source** (the correction applied to every fitted opening, so in sample):

| Source | Openings | Bias of the prediction | Kept within 2 points | First player's score on kept |
|---|---:|---:|---:|---:|
| plausible | 2,613 | -0.14 (0.02) | 73.6% | 58.0% |
| random | 3,387 | +0.11 (0.03) | 21.3% | 46.8% |
| 2-ply | 315 | +0.00 (0.09) | 39.4% | 61.7% |

The books then searched 436 to 495 plausible candidates for 330 openings of a length and book, and
1,327 to 2,352 random ones.

**Conclusions.** One correction a length serves both sources: their biases are a tenth of the
window. Plausible lines are three and a half times as likely to be even, and their games are drawn
four to six times as often, which is what lines an engine would play should look like, but a drawn
pair says nothing about which engine is stronger. Whether the v3 books separate engines sooner than
v2's did is not measured, and cannot be read from gates at the two handicaps; a match of two
engines of known difference on each source's openings would answer it.

## 2026-12-14: what is the empty board worth with best play?

The rules give Player 2 5.5 points without a measurement behind them, and the balanced books keep
only openings that a search predicts to be even at 5.5, so their results say nothing of the empty
board. Exact solving stops at 5x5, where the values are 7, 0, and 8 points on 3x3, 4x4, and 5x5
([solved-boards.md](solved-boards.md)).

**Minimax against itself.** Minimax (0.17.1, net run2/g000, one thread, 64 MiB) plays the same
moves at any handicap and maximizes the margin, so a game's final margin estimates the value of
the position it started from, at that strength. It played itself from the empty board and from
each of the 315 two-move openings of `systematic-2ply-v1.txt`, a fixed number of nodes a move.
The estimate takes Player 2's best reply (the least margin) to each kind of first move, and then
Player 1's best first move. Above 10M nodes only the 111 openings after the four best first moves
at 10M (c3, c4, b3, d4) were played.

| Nodes a move | 100k | 1M | 10M | 30M | 100M |
|---|---:|---:|---:|---:|---:|
| two-move estimate | +6 | +7 | +7 | +7 | +7 |
| the game from the empty board | +6 | +7 | +8 | +7 | +8 |

At 10M and 30M c3 and c4 are worth +7 and b3 and d4 +6 (a corner -2 at 10M); after c3 or c4 Player
2 has one to three replies that hold Player 1 to 7 and none that hold it to 6. At 100M c4 and d4
are worth +7, c3 +6, and b3 +5: Player 2 holds Player 1 to 7 with 3 of the 27 replies to c4 and 1
of the 9 to d4, and to 6 with none. Which first moves reach 7 changes from one strength to the
next; the best of them stays at 7 from 1M nodes up. A single search of the empty board for 2·10⁹
nodes (depth 19) scores +7 (3 half-points after the 5.5-point handicap).

**MCTS against itself.** The built-in MCTS, whose net learned from random playouts' games and not
from minimax's data, played itself from the same 315 openings at 6.5 and at 7.5 points. At both
100k and 1M simulations a move, Player 1 won at 6.5 against every reply after c3 (27 of 27) and
d4 (9 of 9), and at 7.5 every first move had a reply that Player 2 won: Player 1 gets 7 and not
8. Its margins give +7 at both handicaps and both strengths. In its own self-play corpus
(mcts2/g001: 10,000 games from the empty board, 2,000 simulations, the first 12 moves drawn by
visits) Player 1 leads by a median 8 points and is even at about 8.5, with the opening's
randomness.

Minimax without a net (`two-ply-closure`) gave no answer: its games swing by tens of points even
at 10M nodes.

So the empty board is worth 7 points to Player 1 with best play, by two engines whose nets share
no data and by two methods. It is not proven: each opening's figure is one game of imperfect
play, the least over replies leans low and the greatest over first moves high, and at 7.5 points
Player 2's result rests on one to three replies to each of the best first moves. At 5.5 points
Player 1 should win. A value is a whole number, so a half-point handicap always gives the game to
one side in theory: 6.5 to Player 1 by half a point, 7.5 to Player 2. A handicap of 7 makes best
play a tie, which under the rules until now, ties to Player 2, is the same as 7.5. On this the owner
made 7 points the game's handicap and a tie a draw, which counts half a point in a match. Scripts
and logs are in `build/game-value/`.

## 2026-12-14: does MCTS's reported chance of winning match how often it wins?

A reported chance should mean what it says: of the positions where the engine says 60%, it should
go on to win about 60% against itself at the same settings. The built-in MCTS (0.17.1, net
mcts2/g000, PUCT c 1) played itself, each side in its own process with tree reuse, `go nodes
100000` a move (about 85 ms), 500 games at each of six handicaps from the same 500 openings of
the rule-generated `development.txt` (not balanced at 5.5; shuffled with seed 20261214). Every
move's reported chance for the side to move was compared with whether that side won. Share won,
by the chance reported, through ply 14:

| Reported | 0.5 points | 5.5 | 8.5 | 10.5 | 15.5 | 20.5 |
|---|---:|---:|---:|---:|---:|---:|
| 0.2-0.3 | 0.06 | 0.00 | 0.18 | 0.16 | 0.26 | 0.16 |
| 0.3-0.4 | 0.32 | 0.06 | 0.32 | 0.35 | 0.25 | 0.27 |
| 0.4-0.5 | 0.42 | 0.30 | 0.39 | 0.39 | 0.27 | 0.34 |
| 0.5-0.6 | 0.68 | 0.64 | 0.49 | 0.48 | 0.54 | 0.45 |
| 0.6-0.7 | 0.73 | 0.90 | 0.57 | 0.48 | 0.61 | 0.58 |
| 0.7-0.8 | 0.95 | 0.99 | 0.74 | 0.74 | 0.63 | 0.71 |
| 0.8-0.9 | 0.99 | 1.00 | 0.92 | 0.90 | 0.77 | 0.78 |
| mean gap, plies 0-14 | .075 | .122 | .052 | .051 | .041 | .053 |
| mean gap, plies 30-48 | .020 | .031 | .024 | .023 | .008 | .007 |

The mean gap is the position-weighted distance between the reported chance and the share won over
ten bins. At the game's own 5.5 points the chance is far too cautious: 65% wins 90%, 35% wins 6%.
The net's own self-play games (mcts2/g001's corpus: 2,000 simulations, the first 12 moves drawn by
visits) show the same at 5.5, less strongly: 75% won 85% through ply 14 and 95% later. Around 8.5
and 10.5 points the chance is about right, and at 15.5 and 20.5 somewhat too confident (85% wins
77 to 78%). Player 1's final margin rose with the handicap, from 7.4 ± 8.5 points at 0.5 to
8.9 ± 9.8 at 20.5: a side plays for more when it needs more.

The net learned from random playouts' games, in which Player 1's final margin from the empty board
spreads 10.2 ± 21.5 points, where in its own games it spreads 9.3 ± 7.5; so it expects more
reversals than its own play makes, which fits the caution at 5.5. Why 8.5 to 10.5 come out about
right is not explained. So the value needs fixing at the game's own handicap as well as at others.
Scripts and the games are in `build/calibration/`.

## 2026-12-14: does MCTS play handicap games better with a net or a search that knows the handicap?

The engines and the runner play at any handicap of Player 2 since 6f64f23 (`position startpos
handicap <n>`, `--handicap-half-points`). MCTS then judges finished games against it, and its net
reads it in the side to move's margin. The question was whether a net trained for handicaps, or a
search that handles them, plays games at 0 to 20 points better than the built-in net, mcts2/g000,
trained at 5.5 alone.

The built-in net's value slope is about 0 through ply 8 (-0.003 to 0.007 logits a half-point),
0.11 at ply 12, and 0.62 at ply 48. So in the opening a handicap hardly moves its value: from the
empty board, 2,000 simulations give Player 1 68 to 70% at every handicap from 0.5 to 20.5 points.

**Offline.** Every position of mcts2/g000's 10,000 self-play games was relabeled with its game's
result at the 21 odd handicaps from 1 to 41 half-points: from the final margin, or for a position
reached by several games from their final margins. At 11 the labels equal the recorded results.
Validation value log loss, by handicap in points:

| | 0.5 | 5.5 | 10.5 | 15.5 | 20.5 | mean of 21 |
|---|---:|---:|---:|---:|---:|---:|
| built-in net | 0.261 | 0.199 | 0.294 | 0.414 | 0.543 | 0.333 |
| mcts-v1 refit to all 21 | 0.226 | 0.219 | 0.249 | 0.277 | 0.298 | 0.255 |
| built-in net frozen, plus a handicap slope per ply | 0.242 | 0.199 | 0.276 | 0.353 | 0.417 | 0.296 |
| the same, slope also by the 19 gain summaries | 0.242 | 0.199 | 0.275 | 0.349 | 0.415 | 0.294 |

The refit is calibrated at every handicap but worse at the game's own. A handicap slope per ply,
separate from the margin's, left the refit as it was (0.254). Freezing the net keeps 5.5 points
exact but closes only half the gap; the rest needs the whole value refit.

**Games, between close engines.** The refit (quantized, `615d438b1047`) against the built-in net,
400 games at 100 ms on `holdout-v2`: at 5.5 points 182-218, 45.5% (40.0 to 50.7), -47 normalized
Elo, accept_null; at 0.5 points 200-200, with 198 of 200 pairs split. Between two close engines on
the balanced books Player 1's final margin is 5.5 ± 3.2 points, so far from 5.5 the colour decides
every game.

**Games, against weaker and stronger opponents.** So each variant played opponents whose strength
makes a handicap game close: MCTS with random playouts (the gates' `playouts`, which the built-in
net beats by about 6.5 points at 5.5) with the variant behind, and minimax with its built-in net
(about 1 point stronger) with the variant behind or ahead. Fixed sides, 200 games a cell on the
same `holdout-v2` openings, 100 ms a move; games the variant won:

| Variant's side and opponent, Player 2's handicap | built-in net | refit | refit, dynamic | built-in, dynamic |
|---|---:|---:|---:|---:|
| P1, behind, playouts, 10.5 | 6 | 12 | 7 | 5 |
| P1, behind, playouts, 15.5 | 0 | 0 | 0 | 0 |
| P1, behind, playouts, 20.5 | 0 | 0 | 0 | 0 |
| P2, behind, playouts, 0.5 | 9 | 9 | 5 | 8 |
| P2, behind, playouts, 2.5 | 51 | 40 | 39 | 36 |
| P1, behind, minimax, 7.5 | 44 | 35 | 35 | |
| P2, behind, minimax, 2.5 | 19 | 17 | 18 | |
| P2, ahead, minimax, 10.5 | 198 | 200 | 199 | 197 |
| P1, ahead, minimax, 0.5 | 200 | 198 | 195 | 197 |

"Dynamic" was an experimental search option, not kept: each simulation's result counted half
against the game's handicap and half against the handicap at which the net's value makes the
root even, taken anew when the root's chance against it left [0.25, 0.75] and only while the
chance against the game's own lay outside that range. It is KataGo's dynamic score utility and
the dynamic komi of Go programs, meant to keep a search's values from saturating when a game is
far from even.

No variant beat the built-in net. Over the five cells where the variant is behind against an
opponent it can catch, the openings that the built-in net won and the other lost against the
reverse: 65 to 49 for the refit (sign test p ≈ 0.16), 71 to 46 for the refit with the dynamic
handicap (p ≈ 0.03), and 22 to 7 for the built-in net with it at 2.5 points (p ≈ 0.01).

Two things explain it:

- **Against playouts, the opponent sets the result.** Player 1's margins pile up just below the
  line: with the built-in net, 80 of 200 games at 10.5 points ended exactly 10 ahead, and 101 at
  15.5 ended 13 to 15 ahead. Minimax, whose margin as
  Player 1 against playouts at 5.5 is 13.9 ± 11.1 points, won 7 of 200 at 10.5 with margins of
  9.2 ± 1.9 and none above 10. Random playouts judge by the real handicap, and like any search for
  the chance of winning they play their best when the result is in doubt: behind at 5.5 they give
  away 14 points, ahead at 10.5 they defend the line.
- **The built-in net already plays a handicap as a win-rate search should.** Behind, it spreads
  its margins: against minimax at 7.5 points, 4.1 ± 4.1, where at 5.5 they are 4.8 ± 2.9. A tree
  averages chances of winning, which is convex in the margin where a side is behind and concave
  where it is ahead, so a handicap makes the search take risks or avoid them though it moves every
  position at a ply alike. The dynamic handicap aims at the expected margin instead and plays more
  solidly (4.9 ± 2.5 with the refit), so it wins less.

Self-play at handicaps was not tried. Relabeling asks the same question if play does not change
with the handicap, and it does (above). But that changes how the values are calibrated, and
better calibration won no games here. Besides, a net learns its chances from the noisy games of
self-play (final margins 21.5 points apart in standard deviation, against 3 in the engine's own
games), so even a calibrated net's chance at a handicap is not the engine's chance. The scripts
and logs are in `build/handicap/`; a match at a handicap other than 5.5 points has no ledger row.

## 2026-12-14: does 0.17.1's package search as fast as 0.17.0's?

Minimax, which returns what 0.17.0 returned, yes: one thread, 0.17.1's positions a second against 0.17.0's, in 1 s searches on new engines after `d4 c3` and after 10 stones, from the released package (`make release-verify` at 794a4cb):

- **Chromium 151** (11 rounds): 1.004 and 0.997 with 0.17.0 timed first, 1.000 and 0.973 with it second, the last with a run of low rounds of 0.17.1; three more pairs, alternating the order: 0.996 to 1.004.
- **WebKit 26.5** (11 rounds): 0.996 and 0.998 first, 0.990 and 0.997 second.
- **Firefox 153** (Mozilla build, 8 sessions of each): 0.996 and 0.999. **Firefox 162** (4 sessions): 1.000 and 1.005.
- **Node 24**, both packages in one process: 1.01 to 1.02 with 0.17.0 timed first and 0.98 to 1.00 with it second (medians of 5).

MCTS on one thread with the net, against 0.17.0 in the same runs: 1.82 and 1.87 times in Chromium (0.69M and 0.73M), 2.08 and 2.11 in Firefox 153 (0.70M and 0.74M), 2.06 and 2.18 in WebKit (0.68M and 0.72M), and 1.67 and 1.68 in Node (0.71M and 0.75M); with random playouts 1.43, 1.41 and 1.42, 1.59 and 1.66, and 1.41 and 1.40 (1.29M to 1.34M). Four threads with the net: 1.43 and 1.41 times in Chromium (1.50M and 1.68M), 1.46 and 1.41 in Firefox 153 (1.47M and 1.63M), and 2.8 and 3.2 in WebKit (1.41M and 1.55M, against 0.50M and 0.49M). Natively, where the tree now lies in huge pages, one thread with a 64 MiB tree runs 1.02M and 1.06M, so the browsers run 0.67 to 0.70 of native speed with the net and 0.83 to 0.86 with random playouts.

## 2026-12-14: why did four threads of MCTS in WebKit run fewer simulations than one?

The release check of 0.17.1 timed MCTS with its net on four threads in the browsers for the first time. In WebKit 26.5 (Playwright 1.62.1) four threads ran 0.33M to 0.35M simulations a second, where 0.17.0's four threads ran 0.48M to 0.50M and 0.17.1's one thread 0.68M; Chromium 151 and Firefox 153 ran four threads 1.35 to 1.4 times 0.17.0's. Two and three threads ran no more than four (0.29M to 0.37M). The loss came with the one-thread speed-up (5418b32: 0.28M), and the threads' change after it won back part (6a36f58).

With the helpers idle, the calling thread alone on the threads' path ran 0.35M, half what the same thread runs on one thread's path, so that path itself was slow in WebKit, before any sharing. Pruning was not the cause: with a tree of 512 MiB, which a search of a second barely fills, the figures were the same. Neither was the exp table's guard, an atomic load of one byte at each lookup: a build without it ran the same. Nor was the tier: searches of 5 s ran no faster, and with WebKit's optimizing compiler turned off (`JSC_useOMGJIT=0`) the path ran 0.29M, so it was optimized. Builds that made groups of the path's atomic operations plain, with the helpers idle so that nothing raced, found it: with the relaxed loads of the nodes' visits, results, and moves plain, the path ran 0.63M to 0.67M; with the two acquire loads of a node's children plain, or the read-modify-writes, 0.36M.

WebKit's two compilers compiled every WebAssembly atomic load on x86-64 as a locked addition of zero (`lock xadd`) until WebKit's change of 2026-10-20 (bug 327931, commit e1bfd55294), which makes them plain loads, as its interpreter already did; on ARM64 the same change makes them `ldar`. A locked addition costs tens of cycles even uncontended, and it is a write: each read of a child's counts while choosing among the children took the line from the other threads, so that every thread added slowed the others. WebAssembly has no other atomic load, since all its atomic accesses are sequentially consistent. 0.17.0 lost less only because the rest of its simulation took twice as long.

So in WebAssembly the threads now read the nodes' counts and moves with plain loads, volatile so that the compiler keeps each one load: WebAssembly, unlike C++, defines a plain load that races with a write, which returns what some writes stored, an aligned word whole on a 64-bit host. The acquire loads that publish a node's children, and every write, stay atomic, and native code reads the counts atomically as before. Simulations a second with the net, medians of 5 searches of 1 s, 64 MiB tree, after `d4 c3` and after 10 stones:

| | before | plain loads |
|---|---:|---:|
| WebKit 26.5, one thread | 0.67M / 0.72M | 0.68M / 0.72M |
| WebKit 26.5, two threads | 0.35M / 0.29M | 0.95M / 1.02M |
| WebKit 26.5, four threads | 0.33M / 0.35M | 1.41M / 1.55M |
| WebKit 26.5, eight threads | | 1.89M / 2.14M |
| WebKit 26.5, four threads, random playouts | 1.17M / 1.13M | 2.28M / 2.33M |
| Chromium 151, four threads | 1.41M / 1.59M | 1.48M / 1.68M |
| Chromium 151, eight threads | 1.88M / 2.10M | 1.95M / 2.18M |
| Firefox 153 (Mozilla), four threads | 1.41M / 1.60M | 1.45M / 1.64M |

Four threads in WebKit now run 2.9 to 3.2 times 0.17.0's four threads (0.49M) and twice one thread, as in the other browsers. On one thread no write races with a load, and the package returned exactly what 0.17.0's returns in 5,128 analyses on one thread. Minimax's threads were not affected noticeably: in WebKit four threads searched 18.3M to 18.5M positions a second, 3.6 to 3.7 times one thread and 2% below Chromium's 18.5M to 18.9M, since its table's reads are spread over 64 MiB.

## 2026-12-14: what more can MCTS's threads gain natively?

Profiled with AMD's instruction-based sampling on four threads (3 s, 256 MiB tree, after `d4 c3`), of the loads served by a line another core had modified, 72% were reads of children while choosing among them, 18% the results added on the way back up, and 6% the visits counted on the way down. Most were nodes deep in the tree, where threads' paths meet by chance (index 4,096 and above); the root and the first nodes after it (indices below 64) drew 5%. So the threads' cost is spread over the tree rather than held at a few nodes that could be given lines of their own.

Pruning is bound by memory, not by being done on one thread: one core read 256 MiB at 56 GB/s and four cores at 58 GB/s, and copying ran 1.27 times as fast on two threads as on one, so pruning on every thread could save about a fifth of its time, about 3% of a search on four threads, and every pruning would depend on it; not done. Prefetching the lines of the next node's children before counting the visit (2, 4, or 8 lines) ran 0 to 3% slower; not kept.

Many of the loads that missed the caches also missed the processor's cache of page addresses (TLB): a tree of 256 MiB spans 65,536 pages of 4 KiB, and the second-level TLB of this machine's Zen 4 holds 3,072. On Linux the tree now lies in 2 MiB pages advised for huge pages (`madvise`, which this machine's kernel honours). Searches of 3 s ran 2.5% more simulations on one thread with a 64 MiB tree and 5.5% with 256 MiB, and four threads 2 to 3% and 4%; in a new process's first second, while the kernel maps the tree, one thread ran 11 to 13% more. The results are the same: 614 searches from the holdout book and 108 late positions in 9 settings returned line for line what 0.17.0's `poe2_mcts` returns. Simulations a second with the net, medians of 10 searches of 1 s, 256 MiB tree, after `d4 c3` and after 10 stones:

| threads | 0.17.0 | 6a36f58 | huge pages |
|---|---:|---:|---:|
| 1 | 0.493M / 0.510M | 0.908M / 0.962M | 1.020M / 1.068M |
| 2 | 0.808M / 0.889M | 1.224M / 1.304M | 1.315M / 1.423M |
| 4 | 1.325M / 1.484M | 1.813M / 1.946M | 1.925M / 2.099M |
| 8 | 1.880M / 2.035M | 2.253M / 2.326M | 2.340M / 2.451M |

With a 64 MiB tree one thread runs 1.02M and 1.06M with the net and 1.55M and 1.44M with random playouts, 1.98, 1.98, 1.54, and 1.44 times 0.17.0.

Its gate against 6a36f58 (`000338-554f65fbbc34` against `000333-6a36f5823cb2`), on one thread: 1,008 to 992, 50.4% (49.7% to 51.2%), undecided after all 2,000 games, as for a speed-up of a few percent with the same results. Four threads against 0.17.0's four threads, 400 games as before: 215 to 185, 53.8% (49.2% to 58.6%), an estimated 45 normalized Elo. The release comparison against 0.17.0 on one thread: 1,140 to 860, 57.0% (55.1% to 59.2%), +88 normalized Elo, against 57.5% (55.6% to 59.6%) for 6a36f58, the same within the intervals.

What remains is the reads of children that other threads have just changed. Writing a position's moves and priors when it is first reached, and a child's node only when a simulation first goes through it, would write and read far fewer lines and hold more of the search in the same tree; it changes when the tree is pruned, and so the results at a fixed number of simulations, which makes it a change of the search to gate, not a speed-up.

## 2026-12-14: why did MCTS's threads gain less from the speed-up than one thread, and what can be removed?

Most of a simulation on threads goes to moving the tree's cache lines from core to core, which the speed-up did not touch, and two costs of the threads alone could go. Counted with `perf stat` over 3 million simulations of PUCT with its net after `d4 c3` (256 MiB tree, the speed-up's commit 5418b32), a simulation took 19.7 thousand instructions in 5.8 thousand cycles on one thread and 23.1 thousand in 11.5 thousand cycles on four. Loads served by another core's cache or by L3 (`ls_dmnd_fills_from_sys.local_ccx`) rose from 5 a simulation to 68, which at about 90 cycles each is the difference. Every simulation writes the visits and the result of each node on its path, so the next thread through those nodes, or through their siblings while it chooses among them, fetches the lines from the core that wrote them. UCB1 with random playouts, which adds one node a simulation and plays out longer, took 38 such loads a simulation and ran 2.5 times one thread's simulations on four. AMD's instruction-based sampling of four threads showed three costs of their own:

- the threads sorted a position's children by prior when they added them, 8% of their samples, where one thread sorts them only when it comes back, which most positions never see (1.6% of one thread's samples);
- each claim of places in the tree took the cache line that also held the address of the nodes, which every thread reads with every node it touches;
- pruning, which the calling thread does alone while the others wait, took 0.28 to 0.30 s of every 3 million simulations on 2, 4, and 8 threads and on 64 and 256 MiB trees: 16% of the time on four threads and 21% on eight. It reads the whole tree three times, for the histogram of visits (30% of it), the marking (30%), and the compaction (40%), each at about 1.2 ms for 64 MiB, close to the memory's speed.

Kept: the threads add a position's children unsorted, with the one of highest prior first, as one thread does, and the first thread to come back once that child has a visit sorts the others, marking the node as a thread adding children does, so that the others judge it by the net meanwhile; and the count of the tree's nodes has a cache line of its own. One thread runs the same instructions as before, to the last digit over 3 million simulations, and returns what 0.17.0 returns: the 614 native searches and the 108 late positions in 9 settings, new and continued, in the release and the debug build, and the package's 5,128 analyses. `make tsan-check` passed, and the threads' tests 30 times in each build.

Simulations a second, medians of 10 searches of 1 s, 256 MiB tree, the three builds taking turns:

| Threads | `d4 c3`, 0.17.0 | 5418b32 | now | 10 stones, 0.17.0 | 5418b32 | now |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.493M | 0.907M | 0.906M | 0.509M | 0.958M | 0.963M |
| 2 | 0.812M | 1.090M | 1.229M | 0.878M | 1.206M | 1.308M |
| 4 | 1.334M | 1.651M | 1.812M | 1.456M | 1.810M | 1.945M |
| 8 | 1.880M | 2.090M | 2.257M | 2.036M | 2.239M | 2.306M |

Two, four, and eight threads now run 1.36, 2.0, and 2.4 to 2.5 times one thread's simulations, 3 to 13% more than at 5418b32, and 1.5, 1.35, and 1.1 to 1.2 times 0.17.0's threads.

Its gate against 5418b32 (`000333-6a36f5823cb2` against `000331-5418b32cfc77`), on one thread as gates are: 1,004 to 996, 50.2% (49.5% to 50.9%), undecided after all 2,000 games, as for a search that is the same. Four threads against 0.17.0's four threads (`000324-de89c881381e`), 400 games at 100 ms on the shuffled `holdout-v2` book, 2 at a time, nothing in the ledger: 207 to 193, 51.7% (47.5% to 56.2%), an estimated 23 normalized Elo.

Not kept or not tried:

- Pruning on all threads at once. Its sweeps already run near the memory's speed, and compacting the tree in place cannot be split among threads without a second copy or a sequential step, so the gain was estimated at about 4% on four threads, for a change that every pruning would depend on.
- Marking the kept nodes during the histogram with the previous pruning's threshold, redone when the threshold differs: consecutive thresholds were the same about half the time, so it would save about 15% of pruning.
- Writing the vector code that compares children once for every target, a class of 1, 2, or 4 doubles over the intrinsics, instead of separately for AVX2, SSE2, and WebAssembly: in four forms it ran 0.3 to 2.1% more cycles on one thread over 3 million simulations, with the same number of operations dispatched (different registers and branches), so the separate versions stay.

What remains is the moving of lines: 44, 66, and 110 loads from other cores a simulation on 2, 4, and 8 threads, against 4.9 on one. A layout that keeps the visits apart from the rest of a node would not reduce it much, since a thread fetches every line another has written since, however the nodes are packed.

## 2026-12-13: where did MCTS spend its time, and how much faster can it search with the same results?

Profiled natively on 0.17.0 (`perf record`, one thread, 64 MiB tree, searches of 1 s), PUCT with its net spent 58% of its time choosing children, comparing every child of each node on its way down with scalar divisions, the unvisited ones too; 12 to 17% making moves in a copy of the position; 11 to 12% in the net; 4 to 7% pruning; and 2 to 3% in `exp`. UCB1 with random playouts spent 73% choosing children, each square root a library call because it may set `errno`, and about 7% each playing out and making moves. In WebAssembly there was one more cause. Link-time optimization and Binaryen had inlined both searches into `Analyzer::analyze`, one function of 214 KB (the next largest is 18 KB), which browsers run unoptimized for much of a search on a new engine: Node's first search of a new engine ran 0.337M simulations a second, 0.420M once optimized, and 0.320M with its baseline compiler alone. The harness creates a new engine for every search, as a site does for its first analysis.

These changes were kept, each only once searches with a fixed number of simulations returned what they returned before:

- PUCT adds a position's children unsorted, with the one of highest prior first, and the next selection there takes it at once. The selection after that sorts the rest by prior once, which a bit of the node records, and from then on a selection stops at the first unvisited child, since no later unvisited child can score higher. A child whose `c × prior` is at most 2e-6 does not stop it: values that small could round to a tie between different priors, which the full scan breaks by square. Sorting every node's children when they are added cost more than it saved (0.59M a second against 0.67M), because most nodes are visited once or never.
- Both searches go down the tree on the players' bitboards instead of making moves in a position, and the net judges a leaf from the bitboards, with tables of each line's patterns and gains computed when the net loads and a table of the 4,096 smallest `exp` terms computed by `std::exp` itself.
- Choosing a child compares four children at a time with AVX2 natively (two with SSE2 where there is no AVX2, as in the debug build) and two in WebAssembly, with the scalar code's operations in its order, so every value is the same double. `-fno-math-errno` makes a square root one instruction.
- Pruning marks a node's children as a range of bits and compacts the tree by scanning words.
- In WebAssembly the search loops call one simulation through a volatile function pointer, which Binaryen cannot inline (`[[gnu::noinline]]` alone was ignored), so the function that runs most stays small and is optimized within milliseconds. Calling batches of 16 simulations delayed that (Node's first search 0.631M against 0.694M).
- Comparing children eight at a time with AVX-512 was slower on this machine's Zen 4 (PUCT 0.68M against 0.95M) and was dropped.

The results stayed the same. 614 native searches from `holdout-v2` openings in 10 settings, and 108 late-game positions of 16 to 48 stones in 9 settings (PUCT at three `c`, a 1 MiB tree, the `mcts-v0` net, UCB1 with playouts for the win and the margin, with MCTS's net, and with minimax's), each on new and on continued trees, returned line for line what 0.17.0's `poe2_mcts` returns, in the release build and in the debug build. The package returned exactly what 0.17.0's returns in 5,128 analyses: all 4,006 `holdout-v2` openings and `d4 c3`, the late positions on new and continued trees, handicaps from 0 to 200 half-points, a 1 MiB tree, random playouts, and minimax.

Simulations a second on one thread, medians of 9 searches of 1,000 ms (11 in Chromium and WebKit, two sessions of 9 in Firefox), each on a new engine, in parentheses against 0.17.0 in the same runs:

| | net, `d4 c3` | net, 10 stones | playouts, `d4 c3` | playouts, 10 stones |
|---|---:|---:|---:|---:|
| native release build | 0.97M (1.88) | 1.02M (1.90) | 1.45M (1.45) | 1.40M (1.39) |
| Node 24 | 0.71M (1.67) | 0.75M (1.68) | 1.34M (1.41) | 1.34M (1.40) |
| Chromium 151 | 0.69M (1.82) | 0.73M (1.87) | 1.30M (1.43) | 1.32M (1.43) |
| Firefox 153 (Mozilla) | 0.70M (2.08) | 0.73M (2.09) | 1.29M (1.42) | 1.31M (1.43) |
| WebKit 26.5 | 0.68M (2.09) | 0.72M (2.18) | 1.31M (1.58) | 1.33M (1.66) |

The browsers now run the net's search at 0.70 to 0.73 of native speed, where 0.17.0's ran at 0.62 to 0.74, and random playouts at 0.89 to 0.92. Four native threads with the net ran 1.66M after `d4 c3` and 1.81M after 10 stones (medians of 10, 256 MiB tree), 1.26 and 1.25 times 0.17.0's: the threads gained less than one thread did, so four now run 1.7 times one thread's simulations, where they ran 2.5 times.

Minimax's code did not change, but it is in the same engine file. In Chromium and in Firefox 153 and 162 it searched as fast as with 0.17.0 (0.995 to 1.007). In WebKit after `d4 c3` it searched 0.988 to 0.999 of 0.17.0's positions in 8 comparisons of 11 and 21 rounds, and after 10 stones 0.994 to 1.003. In Node, one package a process under `perf stat` (8 pairs of 20 million positions at each of three positions), it searched 0.991 to 0.998 of 0.17.0's positions, running the same number of instructions to four digits in 0.3 to 0.6% more cycles. The engine file's static data grew by 864 bytes, which moves every address of the memory after it. The same instructions taking more cycles fits a change in where the data lies, but that is not shown.

## 2026-12-13: does 0.17.0's package search as fast as 0.16.0's?

Yes, minimax and random playouts, which return what 0.16.0 returned. One thread of minimax, 0.17.0's
positions a second against 0.16.0's, in 1 s searches on new engines after `d4 c3` and after 10
stones:

- **Chromium 151** (11 rounds): 1.008 and 0.994 with 0.16.0 timed first, 1.002 and 1.008 with it
  second.
- **WebKit 26.5** (11 rounds): 1.014 and 1.012 first, 1.006 and 1.002 second.
- **Firefox 153** (Mozilla build, 8 sessions of each): 1.000 and 1.001. **Firefox 162** (4
  sessions): 1.007 and 0.991 (medians).
- **Node 24**: 0.994 with both packages in one process (8 pairs), as 0.16.0 measured against
  0.15.0 that way (0.991). One package a process: 1.001, 1.002, and 1.004 at 20 million positions
  on one engine after `d4 c3`, from the start, and after 10 stones (8 pairs each), with 0.9997
  times the instructions; 1.001 to 1.005 in searches of 5 million positions on 20 new engines (8
  sets); `createEngine` 23.3 ms against 23.2 ms (medians of 30).

A process that makes 20 engines, each searching a million positions, counted 1.4% more
instructions with 0.17.0 in four runs of five (0.1% in the fifth) and took no longer (4.44 to 4.48 s
against 4.46 to 4.53 s). With V8's baseline compiler off, so that the whole module is compiled
optimized at once, 0.17.0's process counts the same 58.7 billion instructions as in its default
runs and 0.16.0's 0.3% fewer, so the difference is most likely V8 compiling all of 0.17.0's larger
module optimized, on its background threads, where it compiles only 0.16.0's hot functions; why it
does so was not found. The searches themselves execute the same instructions.

MCTS with random playouts (0.17.0's `evaluator: "random-playouts"` against 0.16.0's MCTS): 1.011
in Chromium, 1.000 to 1.012 in WebKit, 0.999 to 1.002 in Node, 1.002 and 1.000 in Firefox 153 (2
sessions). PUCT with the net, in the same runs: 0.38M and 0.39M simulations a second in Chromium,
0.33M in WebKit, 0.34M and 0.35M in Firefox 153, and 0.42M and 0.44M in Node.

## 2026-12-13: how does MCTS play with its own net by default, and on threads?

Better than with random playouts, and level with minimax: `poe2_mcts` with its built-in net
`mcts2/g000` (PUCT, c 1) scored 66.2% against 0.16.0's default, random playouts with UCB1, in its
gate (`000322-5d9f37a9c272` against `000308-bc835be3e504`, 136 games at 100 ms a move on the
shuffled `holdout-v2` book, 95% interval 58.3% to 75.7%, `accept_alt`), and 56.0% against minimax
with its built-in net `run2/g000` on the same build (200 games, 48.6% to 63.9%, nothing in the
ledger), where random playouts scored 26.6% (2026-12-11).

PUCT then got threads as UCB1 has them (commit de89c88): one tree without locks and a virtual loss,
and a position's children made by the first thread to reach it, which claims them as one block,
while the others judge the position by the net. One thread searches as before: for 201 openings
and the 16 positions of one game, every line `poe2_mcts` printed at fixed simulations was the same
as at 5d9f37a in every configuration tried (random playouts, UCB1 with minimax's net and with the
MCTS net, PUCT with the built-in net, with the `mcts-v0` reference net, with a 1 MiB tree that pruned
16,360 times, and with tree reuse off, `--puct 1.5`, and `--first-play-reduction 0.1`), 3,234
searches. Simulations a second of the release build in 1 s searches with a 256 MiB tree, medians of
5:

| Threads | After `d4 c3` | After 10 stones |
|---:|---:|---:|
| 1 (5d9f37a) | 490,944 | 596,800 |
| 1 | 495,680 | 602,688 |
| 2 | 807,446 (1.63) | 1,016,505 (1.69) |
| 4 | 1,322,637 (2.67) | 1,642,602 (2.73) |
| 8 | 1,894,528 (3.82) | 2,266,849 (3.76) |

Less than UCB1's 2.85 and 4.43 with four and eight threads after `d4 c3` (2026-12-12). Four
threads against one on the same build (`000324-de89c881381e`), 400 games at 100 ms on the
shuffled `holdout-v2` book, 6 at a time, nothing in the ledger: 213 to 187, 53.2% (48.1% to
58.6%), an estimated 35 normalized Elo, where UCB1's four threads scored 55.2%. Its gate against
`000322`, on one thread as gates are: 533 to 535, 49.9% (49.2% to 50.6%), `accept_null` after
1,068 games, as for a search that is the same. `make tsan-check` passed with three new PUCT tests
on threads.

On one thread, PUCT with the net makes tree reuse change no result at a fixed number of visits.
In 21 games of the engine's own moves from the holdout book, every search of a position with more
than one move (987 at 5,000 and at 20,000 visits) gave the same best move, `wdl`, and principal
variation as with `--tree-reuse off`, and only `depth` and `seldepth`, which count the search's own
simulations, differed; with random playouts 931 of 1,008 differed. The net judges a position
alike wherever the search meets it, and selection at a node reads only that node's subtree, so a
position's subtree grows as a search of it alone would. At 20,000 visits a search started with 0.59
of them already done on average (the median 0.71).

The net reads the handicap only through the side to move's margin, and learned from games with
the default 5.5 points, so its chances at another handicap extrapolate and move too little early in
a game. In the package (on one thread, 20,000 visits), after `d4 c3`, Player 1's win rate was 0.827
against no handicap, 0.778 against 5.5 points, 0.682 against 20, and 0.346 against 500, which
Player 1 cannot overcome; random playouts gave 0.732, 0.645, 0.434, and 0. After 30 stones the net's
search gave 0.978, 0.920, 0.013, and 0.000: simulations finish games there. The net never predicts
a draw, so with a whole-point handicap its search's draw rate counts finished games only (0.000
after 30 stones against 5 and 6 points, where random playouts drew 3%).

The package's PUCT search gives the native engine's: for 201 openings of the holdout book (every
20th), at 20,000 visits from a new tree, the package in Node returned the native engine's best
move, principal variation, and win rate (to the 4 decimals it prints) every time, so `exp` in the
net's values and priors agreed between Emscripten's C library and glibc.

In the package, built from the working tree before 0.17.0, PUCT with the net ran 0.38M and 0.39M
simulations a second in Chromium 151 after `d4 c3` and after 10 stones, 0.33M and 0.35M in a
Mozilla Firefox 153, 0.33M in WebKit 26.5, and 0.42M and 0.44M in Node 24 (medians of nine 1 s
searches, each on a new engine, the browsers' in a Worker of an isolated page), 0.62 to 0.83 of the
native release build's 0.51M and 0.54M with a 64 MiB tree. Random playouts run at 0.82 to 0.95 of
native speed (0.92M in Chromium, 0.83M in WebKit, and 0.95M in Node after `d4 c3`, against the
native 1.01M); why the net's search keeps a smaller share is not measured yet. In the same runs random playouts ran as fast as in 0.16.0 in Chromium,
WebKit, and Node, and one thread of minimax in Chromium and WebKit (ratios 0.99 to 1.01).

## 2026-12-13: does minimax search as fast once the package can run it without a net?

Yes in Chromium, Firefox, and WebKit; in Node, searches of a second run about 0.5% slower, for where
V8 places the same code and data. 0.16.0's engine file adds `createEngine({ evaluator })`. Of its
886 functions, 500 are 0.15.0's and 384 differ only in numbers, mostly static addresses 64 bytes
higher, because the option's strings (`evaluator`, `pattern-gain`, `two-ply-closure`, `static`)
come before them; the other two are bindings code, reached through the function table. Both
packages execute the same instructions to 1 part in 100,000 (`perf stat`, 20 million positions on
one engine, and 5 million on each of 20 new engines). One thread of minimax, 0.16.0's positions a
second against 0.15.0's:

- **Chromium 151:** 1.006 and 1.004 with 0.15.0 timed first, 0.995 and 1.001 with it second (11
  rounds each).
- **Firefox 153** (Mozilla build, 8 sessions of each): 0.999 after `d4 c3`, 1.0025 after 10
  stones. **Firefox 162** (4 sessions): 0.993 and 1.001.
- **WebKit 26.5**, one package a session (8 each): 0.998 and 1.003. With both in one page, 0.16.0
  ran 4.4% slower through all 11 rounds of 2 sessions of 8, both times timed first, and 0.15.0
  never did; with one package a session no session was slow.
- **Node 24**, one package a process: 1.0014, 0.9983, and 1.0071 at 20 million positions after
  `d4 c3`, from the start, and after 10 stones (26 pairs). In searches of 1 s or 5 million
  positions on new engines, 0.9924 and 0.9955 (8 pairs each) and 0.9959 (9 sets), with 0.5% more
  cycles; 0.9908 with both packages in one process (5 sets).

A build of 0.15.0 with only 0.16.0's bindings (the option, its strings, and `info.evaluator`; the
search and the adapter untouched) differs from 0.16.0's engine file in 3 functions and moves the
data by the same 64 bytes. In Node it searched 0.9978 times 0.15.0's positions, and 0.16.0 0.9981
times its (9 sets, neither distinguishable from zero alone). Layout-only variants, which search
exactly as the originals, spread as far: each file disassembled and reassembled, and 0.16.0's with 1
to 3 empty functions before the rest, ran 0.9994 to 1.0066 of 0.15.0 in a rotation of seven
packages (6 sets), where the reassembled 0.15.0 ran 1.0051 and 0.16.0 itself 1.0044.

Without a net, minimax in Node searches 0.87 to 1.01 times the positions a second of the net and
reaches the same depth in a second (12, and 13 after 10 stones).

Conclusion: the search does the same work. Node's half percent in short searches follows where the
code and data land, which any change to the engine file moves, as Firefox's did (below); Chromium,
also V8, shows none.

## 2026-12-13: how quickly does a stopped analysis return, and what does stopping cost?

Within a millisecond, and nothing measurable. An analysis with `stopId` reads `stopSignal` where it
reads its clock (minimax every 256 positions, MCTS every 64 simulations). In Node, with 12 stops at
random times in the first 5 s after `d4 c3`, minimax returned 0.15 ms after the other thread's store
(median; worst 0.66 ms) on one thread and 0.15 ms (0.32) on four. MCTS returned 0.40 ms (0.55) on one
and 0.38 ms on four, except once at 58 ms, when the store came while it pruned its full tree, which it
does not interrupt. Stopped from a cross-origin isolated page, Chromium 151, Firefox 153, and WebKit
26.5 returned 0.2 to 0.6 ms after the store, for both searches on one and four threads.

Searches without a stop give 0.13.1's results: minimax at 20,000 and 200,000 nodes, depth 5, and
with two-ply closure, and MCTS in five configurations of 201 positions each, natively, with no
difference; and the package against 0.13.1 (`same.mjs`, three request sets). Speed on one thread,
against 0.13.1:

- **Minimax:** Chromium 151 0.999 to 1.006 (three runs), WebKit 26.5 0.999, Node 0.997, Firefox
  153 1.0031 (12 interleaved sets, paired t +1.9), and Firefox 162 0.9999 (4 sets).
- **MCTS:** the same within noise, with Firefox 153 at 1.0046 (4 sets).

Natively, at 100 ms a move on `holdout-v2`, MCTS with the change scored 51.3% against 0.13.1's in its
gate (2,000 games, 95% interval 48.6% to 54.1%, no decision), as expected from searches that did not
change. It scored 25.0% against minimax with the built-in net (200 games, 17.0% to 32.2%; 0.13.1
scored 29.0%).

The engine file is 1,209,688 bytes against 1,174,081 (+35.6 KB), but gzipped it is 243,997 against
245,436 (−1.4 KB). It has the same template instantiations. LLVM's link-time inliner now inlines the
constructor of one root search (symmetry, no table, two-ply closure, time and node checks) at its 60
call sites in `BrowserAnalyzer::analyze`, about 600 bytes each, where 0.13.1 called it. The search
functions are the same size.

In one Chromium run, 10 of 44 MCTS rounds of the new builds ran at a third of their speed (0.30 to
0.38 M/s against 0.91). None of 480 later rounds did: the same sequence twice, MCTS alone, and first
analyses in a newly started browser. So it is not what a page gets, and its cause is unknown.

The fix for Firefox's code placement (2026-12-13, below) was tried with this change and did not
help. A table entry that is all zero bytes when empty (best move index 0 instead of 255; no probe
reads it in an empty entry) turns the table's setup into one `memory.fill`, and the `Analyzer`
constructor loses its loop and half its size. Its results against 0.13.1:

- Firefox 153: 1.0006 (12 sets, t +0.4), behind the same build without it (1.0031).
- Firefox 162: 1.0039 (4 sets, t +0.8).
- Node and WebKit: about 0.99.

It is not applied. Taking the loop out of what Firefox compiles first does not bring back the 0.5%.

## 2026-12-13: why does Firefox search minimax more slowly since 0.12.0?

Because Firefox places minimax's compiled code 400 bytes earlier, and it costs about 0.5%, not 1%.
In a Mozilla Firefox 153, 32 interleaved sessions of each package (a new engine for each 1 s search,
9 rounds), one thread of 0.13.0's minimax searched 0.9946 times 0.12.0's positions a second (paired
by set, sd 0.0064, t −4.8): 0.9931 after 10 stones and 0.9962 after `d4 c3`. 0.13.1's searched
0.9942 (6 sets). A session's mean varies by 0.3 to 0.6%, which is why sets of three or four
sessions put the loss anywhere from 0 to 1.5% and placed it at different commits.

Both packages execute the same instructions per position (2,982.2 and 2,982.1, `perf stat` on the
search thread); 0.13.0 takes 0.3% more cycles and 5% more op-cache misses. Firefox compiles a hot
WebAssembly function with its optimizing compiler when it first gets hot and appends the code after
that of the functions before it, 16-byte aligned and without random padding on Linux. The first to
get hot is the `Analyzer` constructor, which holds the transposition table's initialization loop
(inlined by Binaryen; a million iterations for 64 MiB). Since the threads commit added two error
messages to the MCTS setup inlined into the same constructor, its compiled code is 400 bytes shorter
(3,168 bytes against 3,568), so every minimax function lands 400 bytes earlier: the hottest loop
starts 16 bytes past a 64-byte boundary instead of on one. Of 31 packages built since 0.12.0, all
but one put the hot code at one of these two offsets, the fast packages of the earlier bisection at
0.12.0's and its slow ones at 0.13.0's. That is also why padding the data, aligning the tables, and
adding empty functions changed nothing: none of them moves what Firefox compiles first. A build of 0.13.0 that changes only
the constructor's compiled length (`[[gnu::noinline]]` on the table's resize and clear, which
Binaryen inlines again; the same results) puts the code back at 0.12.0's offset and searched 1.0041
times 0.13.0's positions (t +4.4, 32 sets). In Firefox 162 the offsets are different again and that
build gains nothing; in Chromium, WebKit, and Node neither package differs from 0.12.0 beyond their
noise (`build/perf-investigation/ff-minimax/REPORT.md`).

Conclusion: the loss is code placement in one browser version, set by the size of whatever Firefox
compiles first, and any change to the engine file can move it either way. A fix that lasts would take
the table's initialization out of that first function: a loop Binaryen may not inline, or empty
table entries that are all zero bytes so that a new table is one memory fill. The second, built
with the stop call, did not bring back the 0.5% (above).

## 2026-12-12: how much faster are MCTS's random playouts on bitboards alone?

About one and a half times, natively and in every browser, with the same results. A playout drew
its moves and made each on a full `Position`, about 45 calls a simulation that update every line
through the move, the score, the hash, and an undo record, only for the final score to be read. It
now draws the same random numbers in the same order, records only which player takes each square,
and scores the full board once from the two bitboards (`score_of_pieces`, which a test compares
with the full scoring on 4,000 boards of every density). The release build returned 0.13.0's
results in all 1,005 searches of the identity check (random playouts, net values, the margin
objective, PUCT, and UCB1 with an MCTS net) and ran 1.51 and 1.39 times its simulations a second
after `d4 c3` and after 10 stones (1 s searches, medians of 10).

One thread of MCTS in the browser package, in simulations a second against 0.12.0 (Chromium and
WebKit 11 rounds in both orders, Firefox four sessions of each engine file, Node a reused engine
over 1 million simulations, in both orders):

| | Node 24 | Chromium 151 | WebKit 26.5 | Firefox 153 (Mozilla build) |
|---|---:|---:|---:|---:|
| 0.13.0, after `d4 c3` | 0.97 | 1.01 | 1.01 | 1.00 |
| 0.13.0, after 10 stones | 0.98 | 1.01 | 1.01 to 1.02 | 1.00 |
| bitboard playouts, after `d4 c3` | 1.68 | 1.64 | 1.56 | 1.68 |
| bitboard playouts, after 10 stones | 1.51 | 1.53 | 1.43 | 1.56 |

Four threads ran 1.25 to 1.42 times 0.13.0's four threads in Chromium but only 1.05 to 1.16 in
WebKit, presumably because WebKit's atomic operations cost the most and shorter simulations meet
them more often; not measured. One thread of minimax searched 0.990 to 1.011 times 0.12.0's
positions a second in Chromium, 0.985 to 1.003 in WebKit, 0.99 to 1.02 in Node, and 0.993 in
Firefox, where 0.13.0's searched 0.991 to 1.000.

Before this, three smaller changes to the out-of-line playout were timed against 0.13.0's loss in
Node: inlining it into both simulation loops, keeping its generator in a local, and that without
copying the position. None was at least as fast as 0.12.0 in all four engines: inlining brought Node
back to 0.99 and 1.00 but cost Chromium and WebKit 1 to 2%, and four threads in Chromium 6%; the
two others kept Chromium and WebKit 1 to 3% above 0.12.0 but left Node at 0.97 to 0.99 and cost
Firefox up to 3% (`build/perf-investigation/variants/`). Each engine's compiler moved 1 to 3% with
such changes, more than any of them gained.

At 100 ms a move on the shuffled `holdout-v2` book, one thread each, the faster MCTS (`000301`)
scored 55.1% against 0.13.0's in its gate (237 to 193, 95% interval 50.0% to 60.6%, an estimated
+52 normalized Elo, `accept_alt` after 430 games) and 29.0% against minimax with the built-in net
(200 games, 20.7% to 36.6%; 0.13.0's MCTS scored 25.5% in 200).

Conclusion: the playout's work, not the layout of its code, was worth changing; the bitboard
playout recovers the Node loss many times over, plays stronger in the same time, and leaves
minimax as it was.

## 2026-12-12: where does MCTS stand against minimax at 1 s a move?

Closer than at 100 ms, and reuse adds to it. One thread each, 200 games each at 1 s a move on the
shuffled `holdout-v2` book, 6 at a time, nothing in the ledger:

| Match | Score of MCTS | 95% interval |
|---|---:|---:|
| MCTS of `000288` (pruning and reuse) against minimax with the built-in net | 38.5% | 30.6–45.3% |
| MCTS of 0.12.0 (`000276`) against minimax with the built-in net | 33.5% | 25.6–39.9% |
| MCTS of `000288` against MCTS of 0.12.0 | 53.5% | 45.7–61.6% |

At 100 ms a move MCTS scored 26.6% (0.12.0, 1,000 games) to 29.0% (`000286`, 200 games) against
the same minimax. A 256 MiB tree does not fill in 1 s natively, so pruning plays no part here; in
the browser package, whose 64 MiB tree fills after about 2.5 s, it does in any longer analysis.

## 2026-12-12: does the browser package keep its speed with pruning, reuse, and threads?

In Chromium and WebKit, yes. In Node, MCTS runs 2 to 3% fewer simulations a second than 0.12.0's,
mostly because the threads commit took its playouts out of the search loop; in Firefox one thread
of minimax searches about 1% fewer positions a second, for a reason not found. Packages built from
HEAD (`923cc4a`) and from 0.12.0, timed as in the entry "what do MCTS's progress reports, depths,
and draws cost?" below, in positions a second:

| | Chromium 151 | WebKit 26.5 | Firefox 153 (Mozilla build) |
|---|---|---|---|
| minimax, one thread, after `d4 c3` | 0.996 to 1.004 | 0.996 to 1.009 | about 0.99 |
| minimax, one thread, after 10 stones | 0.997 to 0.999 | 0.995 to 0.998 | 0.984 to 0.99 |
| MCTS, one thread (`d4 c3`, 10 stones) | 0.57M, 0.61M (0.12.0: 0.56M, 0.60M) | 0.53M, 0.56M (0.53M, 0.55M) | 0.54M, 0.59M (0.54M, 0.58M) |
| MCTS, four threads | 1.47M, 1.60M | 1.07M, 1.10M | 1.42M, 1.46M |

Chromium and WebKit ran 15 rounds in both orders, and Firefox several sessions of one engine file
each, alternating with 0.12.0's. In Node, minimax averaged over both orders is about 1% faster than
0.12.0's, and MCTS 1.5 to 3% slower in either order. The 1 to 2% MCTS loss that Chromium and
WebKit showed at `60f0d6a` is gone at HEAD, though the loop's code is no longer 0.12.0's (below).

MCTS in Node lost about 1% by the reuse commit and 1.5% more with the threads commit (Node 24, a
reused engine, 1 million simulations a round: 0.988 and 0.972 of 0.12.0 after `d4 c3`). An
earlier check found the simulation loop 0.12.0's instruction for instruction, but it was made on
the package of `60f0d6a` and does not hold at the threads commit. Binaryen, which Emscripten runs
after the link, inlines a function that has one caller; the threaded loop became the playout's
second caller, so the playout and `std::log` stay out of line, and V8 in Node 24 does not inline
them either (`--trace-wasm-inlining`: above its limit of 500 instructions). Out of line, the playout
is passed the random generator by reference, which as far as the compiler knows the moves it makes
could change, so it loads and stores the generator's state at every move, about 90 memory
operations a simulation, and it copies the 272-byte position it is passed by value. Chromium and
WebKit run that code about 1% faster than 0.12.0's, and Node 2 to 3% slower.

Where the Firefox loss came from is not settled. In four sets of sessions the packages of `60f0d6a`
and of the reuse commit searched as many positions as 0.12.0's there and the threads commit's
about 1% fewer, and a build of the reuse commit with only the threads commit's MCTS files was as
slow as the threads commit. But in a later four sessions each, after `d4 c3` and after 10 stones,
the reuse commit's package itself searched 0.994 and 0.988 times 0.12.0's positions, a build of it
with only the threads commit's two new error strings 0.990 and 0.986, and one with only its new
tree container 0.996 and 0.988: a session's mean varies by about 1%, more than sets of four
resolve. Minimax's search functions are byte for byte 0.12.0's in every one of these packages.
Moving all static data 512 bytes down or 1 KiB up (`-sGLOBAL_BASE`), padding it by 32 bytes,
aligning minimax's tables to 64 bytes, moving every function's code by adding one to three empty
functions before it, moving the stack back to 0.12.0's offset in its page, and limiting Binaryen's
inlining of functions with one caller to 1,000 or 10,000 instructions, which splits the function
that holds both searches, each left it at 0.985 to 0.995, and so did a package of HEAD with the
threaded search compiled out (4.99 to 5.01 million after 10 stones in three sessions, HEAD 4.99 to
5.04, 0.12.0 5.04 to 5.09). So it follows neither where minimax's code or data lies in the module
nor the threads' code being there.

Conclusion: Chromium and WebKit keep their speed. MCTS's loss in Node has a cause in the code,
which inlining the playout again should undo. One thread of minimax in Firefox is about 1% slower
for a reason not found: its code is 0.12.0's, and no change to the module's layout tried here
moves it.

## 2026-12-12: how much do threads sharing one tree give MCTS?

About as much as they give minimax: four threads scored 55.2% against one at 100 ms a move.
Commit f23da8a lets `--threads <n>` search each position with n threads that share one tree
without locks, with a virtual loss: a simulation counts its visit at each node on its way down,
before its result ([mcts.md](mcts.md#threads)). One thread searches as before: at fixed
simulations it gave every `info` line of `000286` in 804 searches.

Simulations a second of the release build of `000288-f23da8ac90cb` in 1 s searches with a 256 MiB
tree, medians of 5:

| Threads | After `d4 c3` | After 10 stones |
|---:|---:|---:|
| 1 | 665,000 | 710,000 |
| 2 | 1,135,000 (1.71) | 1,211,000 (1.71) |
| 4 | 1,897,000 (2.85) | 2,195,000 (3.09) |
| 8 | 2,946,000 (4.43) | 2,848,000 (4.01) |

Four threads against one on the same build, 400 games at 100 ms on the shuffled `holdout-v2`
book, 6 at a time, nothing in the ledger: 221 to 179, 55.2% (95% interval 50.3% to 60.6%), an
estimated 57 normalized Elo. Minimax's four threads scored 55.0% against one (2026-12-06). Six
games at a time kept up to 15 of the machine's 16 logical processors busy, so the four threads got
less than the 2.85 times above.
Its gate against `000286`, on one thread as gates are: 1,017 to 983 in 2,000 games, 50.8% (48.2%
to 53.5%), no decision at the limit, as for a search that is the same.

The threads lose to sharing the tree, not to the processor: eight one-thread engines run side by
side each made 1.13 to 1.14 million simulations in 2 s, as one alone does (1.13 million). Every
simulation writes the visits of the nodes near the root, which every thread reads to choose its
way, so those lines of memory move between the processors' caches. Leaving the root's own results
unwritten, which nothing reads, changed nothing measurable (1.13 to 1.15 million a second on two
threads, against 1.14 to 1.17 million).

Conclusion: threads are worth having, at about the gain minimax's give. Contention near the root
is what to work on to scale further.

## 2026-12-12: what does reusing the tree give MCTS in play?

About 26 normalized Elo at 100 ms a move: reuse won its gate. Commit 4260886 lets a search continue
the tree of the search before it when its position follows that one's root by moves the tree holds
([mcts.md](mcts.md#tree-reuse)). In a game, after `newgame`, each search of the engine starts below
the reply it expected, with the visits the previous search gave that line, a quarter to a third of
them on average (the measurement of the entry "how much of an MCTS analysis could the next one
reuse?" below). Its gate against `000283`, on the release build of `000286-4260886e558d`, at 100 ms
a move on the shuffled `holdout-v2` book, 6 at a time: 605 to 541 in 1,146 games, 52.8% (95%
interval 49.2% to 56.5%), an estimated 26 normalized Elo, `accept_alt`. Against minimax with the
built-in net, 200 games at 100 ms, it scored 29.0% (20.5% to 37.1%), where `000280` scored 28.5%.

With `--tree-reuse off`, and with reuse on for positions that do not follow one another, it gave
every `info` line of `000283` in 804 searches. In the browser package, after `d4 a1 c4` at 20,000
visits, the analysis of `d4 a1 c4 e4` continues the 4,202 visits `e4` had and returns what
`poe2_mcts` returns for the same two searches.

Conclusion: reuse stays on by default, with `maxNodes` counting the root's visits; a bot with
`maxNodes` then decides each move on that many visits, about a quarter of them from its previous
search.

## 2026-12-12: does pruning a full tree keep MCTS improving?

Yes. With pruning, a tree that fills early plays as well as one that never fills, up to 1 s a move
in the scale model, and four times the memory buys nothing measurable. Commit 1dc545b prunes a full
tree before the next simulation: it removes the subtrees below the nodes with fewer visits than the
smallest power of two that frees at least half the tree, and those nodes keep their results
([mcts.md](mcts.md#memory)). The matches repeat the scale model of the entry below, on the release
build of `000283-1dc545b85917`, the shuffled `holdout-v2` book, 6 at a time, nothing in the ledger:

| Match | Time a move | Games | Score of the first | 95% interval | Before pruning |
|---|---:|---:|---:|---:|---:|
| pruned 1 MiB against 64 MiB | 300 ms | 400 | 51.5% | 46.0–57.1% | 11.2% |
| pruned 1 MiB against 64 MiB | 1 s | 200 | 49.5% | 42.4–56.6% | 4.5% |
| pruned 1 MiB against unpruned 1 MiB (`000280`) | 1 s | 200 | 93.5% | 87.0–97.9% | — |
| pruned 1 MiB against pruned 4 MiB | 1 s | 200 | 51.0% | 43.1–58.9% | — |
| PUCT with `mcts2/g000`, pruned against not, 256 MiB | 1 s | 200 | 51.5% | 45.6–57.7% | — |

A PUCT tree of 256 MiB fills after about 0.4 s with that net and was pruned about twice a move,
which changed nothing measurable at this length.

A search that never fills its tree is unchanged: 804 searches (playouts, net value, and the margin
objective at 20,000 simulations, PUCT with `mcts2/g000` at 5,000) gave every `info` line of the
build before. A pruning of a 64 MiB tree takes 65 to 92 ms and frees 55 to 72% of it; a 10 s
search from the empty board pruned 5 times, about 4% of its time, and ran 9% fewer simulations
than without pruning, the rest of the difference being its deeper tree (depth 6 and selective depth
13 against 5 and 9). A pruning of a 256 MiB tree takes 435 ms, about 78 ns a node, most of it
following sibling lists scattered through memory, twice.

Its gate against `000280`, at 100 ms a move where a 256 MiB tree never fills, was even, as it
should be: 937 to 937 in 1,874 games (`accept_null` against 20 normalized Elo).

Conclusion: a long analysis keeps improving, and the browser package's 64 MiB default needs no
raise; a larger tree would reserve more memory at `createEngine`, which a phone may refuse, for no
measured gain. A pruning could follow the sibling lists once instead of twice, at a byte a node.

## 2026-12-12: what does a full tree cost MCTS?

Everything after the point where it fills: a search with a full tree stops getting better, and the
longer it runs on, the further it falls behind one with room. A UCB1 tree holds a fixed number of
48-byte nodes and adds one a simulation; once full, a simulation ends where it would have added a
node and plays out from there, so later simulations only refine the leaves that exist. The
package's 64 MiB tree (1,398,101 nodes) is full after about 2.5 s of analysis in a browser (0.52M
to 0.60M simulations a second) and 2.1 s natively.

As a scale model, MCTS in the package's settings with a 1 MiB tree (21,845 nodes, full after about
33 ms natively) played the same with 64 MiB (never full at these times), both at the same time a
move, on the release build of `000279-60f0d6ababd7`, the shuffled `holdout-v2` book, 6 at a time,
nothing in the ledger:

| Time a move | Full after | Games | Score of the 1 MiB tree | 95% interval | Normalized Elo |
|---|---:|---:|---:|---:|---:|
| 100 ms | a third of it | 1,000 | 25.2% | 21.0–29.2% | −220 |
| 300 ms | a ninth | 400 | 11.2% | 6.6–16.3% | −443 |
| 1,000 ms | a thirtieth | 200 | 4.5% | 1.1–10.7% | −781 |

At 100 ms the loss is as large as MCTS's whole gap to minimax (26.6%, 2026-12-11). In the same
proportions, a browser's 64 MiB tree is full after a third of a 7.5 s analysis and a thirtieth of a
75 s one.

Conclusion: a long analysis needs a tree that makes room when it is full. The plainest way is to
prune in place: when the tree is full, remove the subtrees under nodes with fewer visits than a
threshold, keeping those nodes' own counts and letting them be expanded again, and double the
threshold each time. A search that never fills its tree is unchanged, so results with a simulation
limit below the tree's size stay the same. Expanding a node only on a later visit would change
every search; recycling the least recently used nodes (Powley, Cowling, and Whitehouse, 2017) is
the larger alternative.

## 2026-12-12: how much of an MCTS analysis could the next one reuse?

About half when an analysis board steps forward through a game, and about a quarter between a
bot's moves. Games followed minimax with the built-in net (200,000 positions a move) from
`holdout-v2` openings, and at each position MCTS in the package's settings searched a fixed number
of simulations (`build/mcts-analysis/reuse/`). The table gives the share of them under the move
minimax then played (what a board stepping one move forward could keep), under MCTS's own most
visited move, and an estimate for a bot that plays that move and meets minimax's reply (the move's
share times the reply's share in a new search after it); means, medians in brackets:

| Simulations | Positions (games) | Move played | MCTS's best move | Bot, two plies on |
|---|---:|---:|---:|---:|
| 100,000 | 4,704 (120) | 45% (34%) | 59% (57%) | 24% (18%) |
| 1,000,000 | 1,308 (30) | 53% (50%) | 68% (78%) | 32% (21%) |

Minimax played MCTS's most visited move in 61.6% and 66.5% of the positions. The share is lowest
in the opening (plies 2 to 15: 35% at 100,000) and highest in the middle game (plies 16 to 31:
53%). Counting a move's symmetric twins as the same move changed nothing.

Conclusion: reuse would start an analysis that steps forward with about half the previous one's
simulations, which is worth having on an analysis board. It makes a search's result depend on what
was searched before, as minimax's table does, and it starts the next search with a fuller tree, so
it comes after a tree that makes room when full (above).

## 2026-12-12: what do MCTS's progress reports, depths, and draws cost?

Natively nothing. In the browser package, 0.5 to 2% of MCTS's simulations a second, from how the
browsers compile the code around the search loop and not from more work in it. Commit 60f0d6a adds
the reports, the depths, a draw count in each node, and every line's variation. Natively it returns
0.12.0's results (804 searches: 201 positions with playouts, net values, and the margin objective
at 20,000 simulations, and PUCT with `mcts2/g000` at 5,000), and runs as fast: 0.997 to 1.000 in 1 s
searches over 20 rounds, 32 more instructions a simulation (0.22%), and 0.16% more cycles, within
the old build's spread of 0.55%.

In the package, with the new package timed first, MCTS ran 0.991 to 0.995 of 0.12.0's simulations a
second in Node (fixed simulations, 25 rounds), 0.984 to 0.986 in Chromium 151, and 0.978 to 0.982
in WebKit 26.5 (1 s searches, 15 rounds). It is not the new work: builds of the commit that undo
the draw count and the node's bitfield, or the depth and best-move tracking, or move the report out
of the loop, or all of the work in the loop together, each run as fast as the commit (in Node after
`d4 c3`, 555.5K a second with everything undone, 555.6K for the commit, and 565.7K for 0.12.0). With
everything undone, the loop's WebAssembly is 0.12.0's instruction for instruction except five
comparisons with their operands swapped, and the twelve functions it calls are identical. Binaryen,
which Emscripten runs after the link, inlines every function that has one caller, so both searches,
the adapter, and the result building form one function (3.7 MB of text), and the browsers compile
the same loop more slowly inside the new one. `[[gnu::noinline]]` on the loop did not survive
Binaryen and was 1% slower still.

Minimax's search functions are byte for byte 0.12.0's. One thread searched 1.003 and 1.010 times
0.12.0's positions a second in Chromium (25 rounds) and 1.00 to 1.01 in Node, and after `d4 c3`
5.05M to 5.10M against 5.00M to 5.14M in a Mozilla Firefox 153 (three sessions each); in WebKit
0.994 and 0.993 with 0.12.0 timed first, but 1.002 and 1.000 with it second. So WebKit's harness favours the
first configuration by about half a percent; compare there in both orders. The engine file is
11 KB larger (1,160 KB).

Conclusion: the reports are free; the package's MCTS loses 1 to 2% in browsers to the layout of
one giant function. Keeping the search out of it would need Binaryen's options, a change to the
build that would need minimax's speed measured again in every browser; not tried.

## 2026-12-11: how does the browser package's MCTS compare with minimax?

As before, much weaker, and in a browser it searches exactly as natively. The package's MCTS
(0.12.0) is `poe2_mcts` in its default settings: UCB1 with c 0.5, random playouts, and the win
objective. On the release build of `000276-aaf5e4b7b348`, it played minimax with the built-in net
(`run2/g000`), both on one thread, 1,000 games at 100 ms a move on the shuffled `holdout-v2` book,
6 at a time, nothing in the ledger. It won 266 and lost 734: 26.6% (95% interval 22.6% to 30.3%,
an estimated −220 normalized Elo), with no timeouts. Of the 500 opening pairs it lost both games
of 240, split 254, and won both of 6. The 200 games at c 0.5 of 2026-12-09 scored 27.0%.

A search with a simulation limit gives the native result in the package: after `d4 a1 c4` at
20,000 simulations, `e4` with Player 1's win rate 0.6973, 28 half-points, the principal variation
`e4 f2 c3 c1`, and the same visits on every line, in Node, Chromium 151, Firefox 153, and WebKit
26.5, on plain and isolated pages. Selection calls `std::log`, whose last bit could differ between
C libraries; here it did not.

In 1,000 ms after `d4 c3` and after 10 stones, a new engine ran 0.56M and 0.60M simulations in
Chromium, 0.54M and 0.59M in a Mozilla Firefox, 0.52M and 0.55M in WebKit, and 0.60M and 0.64M in
Node, against 0.67M and 0.72M for the native release build with the same 64 MiB tree: 0.76 to 0.90
of native, where minimax's searches get 0.69 to 0.70. One thread of minimax in the package that
holds MCTS searched as many positions a second as 0.11.0's: 0.996 to 1.008 times in Chromium,
Firefox (three sessions each), and WebKit, and 1.00 to 1.02 in Node (four positions, three runs).
The engine file is 56 KB larger (1,148 KB, 236 KB compressed).

Conclusion: the package can offer MCTS as a second, weaker opponent whose strength `maxNodes`
fixes on every device. Nothing here changes what to try next for MCTS itself.

## 2026-12-11: does more varied data stop MCTS's value from narrowing?

It stops it getting worse, and no more yet. Three nets trained like `mcts2/g001` on more varied
data each scored about even against `mcts2/g000`, where `g001` scored 39%, and none measurably
better. Each was trained by hand outside the workflow with the trainer's settings (design `mcts-v1`,
L2 from 1e-6, 1e-5, and 1e-4 by validation loss, which chose 1e-6 every time), nothing in the
ledger:

- A: the union of `mcts2/g000`'s corpus (playouts' games) and `g001`'s (`g000`'s games at 12
  temperature plies), 815,000 positions: training on the previous generation's games too, as
  minimax's `window` does.
- B: 10,000 new games of `g000` as `g001`'s, seed and all, but with 24 temperature plies. The
  share of game records at a position reached more than once fell from 0.334 to 0.179.
- C: 20,000 new games of `g000` from mixed starts (`poe2_mcts_data --start-plies 46`, a4c87c4,
  [mcts-data.md](mcts-data.md#games)): each game first plays 0 to 46 unrecorded moves by a player
  drawn from minimax's position-source mix, then `g000`'s search plays it out, every move its most
  visited, and records it from there. 517,413 game records; only 664 of its 427,599 positions occur
  among playouts' games. Since a game records only the moves after its start, it has 33,072 game
  records at plies 0 to 11, where the others have 120,000.

Each played 200 games against `g000` (PUCT c 1) on the shuffled `development-v2` book at 100 ms a
move, as `g001`'s diagnosis did, alone and with its value under `g001`'s policy:

| Net | Score | 95% interval | Its value under `g001`'s policy |
|---|---:|---:|---:|
| `g001` (the diagnosis) | 39.0% | 30.0–47.7% | — |
| A, both generations' games | 50.5% | 43.4–57.6% | 54.5% (47.1–62.3%) |
| B, 24 temperature plies | 48.0% | 39.8–56.1% | 43.5% (35.3–51.3%) |
| C, mixed starts | 52.0% | 43.0–61.0% | 48.0% (41.0–54.8%) |

Value log loss on each corpus's test split, plies 0–11 / 12–23 / 24–35 / 36–48 / all:

| Test positions | `g000` | `g001` | A | B | C |
|---|---|---|---|---|---|
| Playouts' games | .520 .199 .080 .037 / .195 | .767 .344 .156 .052 / .310 | .528 .209 .086 .037 / .201 | .649 .273 .122 .041 / .254 | 1.181 .279 .100 .038 / .366 |
| `g000`'s, 12 temperature plies | .467 .229 .144 .101 / .236 | .411 .172 .117 .075 / .194 | .422 .187 .121 .079 / .202 | .432 .200 .124 .084 / .210 | .560 .213 .144 .094 / .253 |
| `g000`'s, 24 temperature plies | .533 .284 .124 .081 / .256 | .517 .318 .114 .071 / .255 | .510 .280 .108 .067 / .242 | .493 .262 .099 .061 / .229 | .703 .323 .121 .076 / .306 |
| `g000`'s, mixed starts | .642 .179 .138 .095 / .157 | .675 .238 .276 .228 / .274 | .682 .168 .145 .122 / .174 | .628 .195 .181 .107 / .178 | .806 .140 .094 .053 / .130 |

A is the even one: about `g000` on playouts' games and about `g001` on `g000`'s. More temperature
plies (B) widen the games too little to matter. C judges the middle and end of games away from
`g000`'s own play far better than any other net, but the opening worst of all, worse than a coin
flip on playouts' games: its corpus holds few early positions, and those follow random moves.

Conclusion: the narrowing that sank `g001` is a matter of data, and each remedy removes it; whether
any makes a generation stronger than its parent is below what 200 games can show (about 8 points
either way). The candidates are C's games together with the earlier generations' (A), which would
give the early game its positions back, judged by a gate rather than 200 games. The nets, scripts,
and match logs are in `build/mcts-pipeline/v1/cheap/` and `build/mcts-pipeline/v1/start/`.

## 2026-12-11: can MCTS's nets climb by learning from their own games?

Not yet. `mcts2/g000`, the first net of design `mcts-v1`, beat random playouts 81 to 27, but
`g001`, which learned from `g000`'s self-play games, lost to `g000`. Its policy was not the
problem; its value was. It learned the positions that games between copies of `g000` reach, and
judges the others, where a search spends most of its time, worse than `g000` does.

Design `mcts-v1` ([mcts.md](mcts.md)) keeps `mcts-v0`'s policy and adds the line patterns and
gain summaries of the entry below to the value: 5,425 parameters, 190 to 200 ns a position
against `mcts-v0`'s 82. Before the run, a copy of `g000` trained outside it on `mcts1/g000`'s
games, the games `mcts2/g000` learns from, played 200 games each against playouts on the
shuffled `development-v2` book at 100 ms a move, nothing in the ledger:

| Search | Value | Score against playouts |
|---|---|---:|
| PUCT c 0.5 | `mcts-v1` | 78.5% (157–43) |
| PUCT c 1 | `mcts-v1` | 75.5% (151–49) |
| PUCT c 2 | `mcts-v1` | 75.5% (151–49) |
| UCB1 c 0.5 | `mcts-v1` | 51.5% (103–97) |
| UCB1 c 0.5 | minimax's `run2/g000` | 53.0% (106–94) |

The run kept PUCT c 1, since 200 games cannot separate the three. Why UCB1 gains so little from
the same value is not measured; it tries every move of a node before searching below it, which
keeps its tree wide and shallow.

`recipes/mcts2.toml` is `mcts1`'s recipe with the new design and an L2 grid of 1e-6, 1e-5, and
1e-4. Its `g000` replayed `mcts1/g000`'s 10,000 playout games byte for byte, and its net has the
screen copy's parameters (the files differ only in name). Each generation took under 2 minutes
of self-play, 26 to 33 minutes of training on 8 threads (`mcts-v0`'s took 9), and a gate on build
`000269-cfe9c70a5765` (`holdout-v2`, 100 ms, 6 workers, alternative 20 normalized Elo). Both
chose L2 1e-6, the grid's lowest, and every fit stopped at its 500 iterations. On each
generation's own sealed test split:

| | g000 | g001 |
|---|---:|---:|
| Learned from | playouts' games | `g000`'s games |
| Distinct positions of 490,000 game records | 454,494 | 360,439 |
| Policy cross-entropy | 2.863 | 2.433 |
| Top move agreement | 23.2% | 40.9% |
| Value log loss | 0.195 | 0.194 |

`g000`'s gate decided `accept_alt` after 108 games against playouts, 81 to 27 (75.0%, 95%
interval 64.7% to 85.4%). `g001`'s decided `accept_null` after 264 games against `g000`, 114 to
150 (43.2%, 95% interval 35.3% to 50.9%), an estimated −60 normalized Elo. Both are in
`eval/results.csv` with kind `mcts-training-gate` and in `models/mcts-index.csv`.

To find which half of `g001` loses, each of these played 200 games against `g000` (PUCT c 1) on
the shuffled `development-v2` book at 100 ms. Policy and value share no parameters, so a hybrid
is the two nets' tables swapped:

| Against `g000` | Score |
|---|---:|
| `g001` at c 1 | 39.0% (78–122) |
| `g001`'s policy with `g000`'s value | 49.0% (98–102) |
| `g000`'s policy with `g001`'s value | 32.0% (64–136) |
| `g001` at c 0.5 | 37.5% (75–125) |
| `g001` at c 2 | 42.5% (85–115) |

The value loses the games, and no constant rescues it. The value log loss of both nets on both
generations' test splits shows why:

| Test positions | Net | Plies 0–11 | 12–23 | 24–35 | 36–48 | All |
|---|---|---:|---:|---:|---:|---:|
| Playouts' games | g000 | 0.520 | 0.199 | 0.080 | 0.037 | 0.195 |
| Playouts' games | g001 | 0.767 | 0.344 | 0.156 | 0.052 | 0.310 |
| `g000`'s games | g000 | 0.468 | 0.229 | 0.144 | 0.101 | 0.236 |
| `g000`'s games | g001 | 0.411 | 0.172 | 0.118 | 0.076 | 0.194 |

`g001` is better on the games it learned from and far worse elsewhere, in the first 12 plies
worse than an even chance (0.693). Games between copies of `g000` follow one player's habits:
after the 12 sampled moves both sides play the most visited move, and 33% of the game records
are at positions reached more than once, against 8% in playouts' games. A search judges many
positions that no such game reaches, and there `g001`'s value was never taught. Its own test
split cannot show this, since its positions come from the same games
([mcts-data.md](mcts-data.md), splits).

On the way, one open question closed: `g000`'s train loss is above its test loss (0.205 against
0.195) because the train split holds more of the early game, 25.0% of its weight in plies 0–11
against 22.0%, where the loss is highest; stage by stage the two splits are alike.

Conclusion: `g002` was not started, since the chain stops at a lost gate, and `g000` remains the
run's best net. A generation's value has to learn from more than its parent's games. Candidates,
not yet chosen: train on earlier generations' games as well, which keeps playouts' varied
positions in every generation; make self-play more varied (more sampled moves, noise in the
root's priors as AlphaZero adds, or openings from a book); or both. The screen, the run's log,
and the diagnosis (`run.sh`, the hybrid nets, `value_cross.py`) are in
`build/mcts-pipeline/v1/{screen,run,diagnosis}/`.

## 2026-12-11: does a line-pattern value make MCTS beat random playouts?

Yes, narrowly: MCTS judging positions by minimax's net, `run2/g000`, through the win-chance
curve, beat MCTS with random playouts. And a value of MCTS's own over the same line patterns,
trained on the self-play games' results, comes close to that net offline.

The `mcts-gate` played `--value net` against the default, random playouts, both UCB1 with c 0.5
on build `000265-139cceed034b`, at 100 ms on the shuffled `holdout-v2` book with 6 workers and
the alternative at 20 normalized Elo. It decided `accept_alt` after 880 games: 472 to 408, 53.6%
(95% interval 49.0% to 58.3%), an estimated 30 normalized Elo. In 286 of the 440 opening pairs
each side won one game.

Offline, with the split and scoring of the entry below, a linear value with `mcts-v0`'s
intercept and margin slope per ply plus `pattern-gain`'s own inputs, trained on `mcts1/g000`'s
game results with L2 1e-5 chosen on the validation games:

| Inputs besides margin and ply | Plies 0–23 | All |
|---|---:|---:|
| Line patterns (1,716 reversal orbits, knots at plies 0, 28, 49) | 0.373 | 0.229 |
| Line patterns and the 19 gain summaries (knots at 0, 12, 24, 36, 49) | 0.369 | 0.219 |
| Line patterns and the 12 ranking features | 0.373 | 0.224 |
| Line patterns, gain summaries, and ranking features | 0.370 | 0.219 |
| All of those and the two-ply closure | 0.370 | 0.217 |
| Gain summaries and ranking features, no line patterns | 0.487 | 0.286 |
| Minimax's evaluation with `run2/g000` | 0.363 | 0.208 |

The line patterns carry nearly all of it; the gain summaries add a little, mostly late in the
game, and the ranking features and the closure nothing. L2 1e-6 and 1e-7 and 1,000 iterations
did no better. `run2/g000` was trained on minimax's labels of far more positions; 10,000 games of
playouts teach a value of the same inputs nearly as much.

Conclusion: design `mcts-v1` takes the line patterns and gain summaries into its value. The
gate's run is in `build/eval/runs/`, its log in `build/mcts-gates/netvalue/`, and the fits in
`build/mcts-pipeline/value-inputs/` (`patterns_fit.py`, `patterns_l2.py`,
`patterns_ablation.py`).

## 2026-12-10: what should MCTS's value read, and learn from?

Line patterns, and the game's result. On `mcts1/g000`'s own games, a value that also reads the
lines on the board predicts the result far better early in the game than `mcts-v0`'s margin, and
minimax's `pattern-gain` evaluation as a single input does as well as a convolutional net trained
on the whole board. Training on the search's root value instead of the result made every value
worse.

The data was `g000`'s 490,000 game records of 10,000 games, split by game (games whose number
ends in 0 for test, in 1 for validation), so that no value could learn a game's result from its
neighbouring positions; each record was joined to its position's gains and margin. Every linear
value kept `mcts-v0`'s intercept and margin slope for each ply and added weights for each of 7
phases of 7 plies over its inputs:

- gain summaries: each side's 6 largest gains, its squares that gain at least 2, 4, 8, 16, and 32
  points, and its mean gain;
- line segments: each side's stretches of a line free of the other side's stones, in all four
  directions, counted by length and by own stones, and its runs by length;
- minimax's evaluation of the position with `run2/g000` (`poe2_minimax_infer`).

The convolutional net read the stones, the ply, and the margin through 5 residual blocks of 64
channels, trained with the board's 8 symmetries for 40 epochs on the GPU. Log loss against the
result on the 1,000 test games, by ply:

| Value, trained on results | 0–5 | 6–11 | 12–17 | 18–23 | 0–23 | All |
|---|---:|---:|---:|---:|---:|---:|
| Ply only | 0.681 | 0.681 | 0.681 | 0.681 | 0.681 | 0.681 |
| Margin (`mcts-v0`) | 0.681 | 0.656 | 0.538 | 0.425 | 0.575 | 0.408 |
| Margin and gain summaries | 0.669 | 0.563 | 0.399 | 0.257 | 0.472 | 0.276 |
| Margin and line segments | 0.623 | 0.484 | 0.322 | 0.221 | 0.412 | 0.244 |
| Margin, gains, and segments | 0.622 | 0.468 | 0.294 | 0.194 | 0.395 | 0.231 |
| Margin and minimax's evaluation | 0.614 | 0.433 | 0.238 | 0.167 | 0.363 | 0.208 |
| All of these | 0.613 | 0.432 | 0.235 | 0.163 | 0.361 | 0.205 |
| Convolutional net | 0.614 | 0.432 | 0.234 | 0.174 | 0.364 | 0.220 |
| The search's root value itself | 0.642 | 0.553 | 0.447 | 0.347 | 0.497 | 0.302 |

So the early game's results can be learned: most of `g000`'s coin flip there was blindness, not
luck. The convolutional net, with 14 epochs or 40, came no closer than minimax's evaluation, and
did worse from ply 18 on, where the exact score matters more; with this much data about 0.36 for
plies 0 to 23 is what a value reaches. The linear fits had converged: the gains and segments fit,
run four times as long, moved by less than 0.001.

Trained on the root value, the mean chance of a win over the self-play search's visits, each
value scored about what the root value itself scores (0.497 to 0.500 for plies 0 to 23 with
minimax's evaluation, the convolutional net, or all inputs, against 0.36 trained on results): it
learns the search's estimate, mistakes included, and a search of random playouts misjudges early
positions. The mean of the two targets fell between them (0.415 to 0.426).

Conclusion: the next design's value reads line patterns, such as `pattern-gain`'s, and learns from
the game's result. A log loss is not a game result: whether such a value makes MCTS beat playouts
is for games to show. The scripts, dataset, and results are in
`build/mcts-pipeline/value-inputs/`.

## 2026-12-10: can MCTS's first net of its own beat random playouts?

No, far from it: `mcts1/g000` lost its gate to random playouts 0 to 70, and every PUCT constant
tried lost about as badly. Its value reads only the side to move's margin and the ply, which is
what minimax's `static` evaluator knows, and that evaluator lost 199 of 200 games to playouts on
2026-12-09. The training pipeline works from end to end; the `mcts-v0` design, deliberately tiny,
is what limits the net.

`recipes/mcts1.toml` is the first MCTS training run ([mcts-training.md](mcts-training.md)). Its
`g000` learned from 10,000 games that MCTS with random playouts (UCB1, c 0.5) played against
itself, 2,000 simulations a move, the first 12 moves drawn in proportion to the visits: 490,000
positions, 454,494 after merging turned and mirrored copies, played in 1 minute 39 seconds on 6
threads. Training took 9 minutes on 8 threads. Validation chose L2 1e-6 (1e-4 gave the same
losses to 4 digits; every fit stopped at its 500 iterations). On the sealed test split (45,591
positions):

| | g000 | Reference |
|---|---:|---|
| Policy cross-entropy | 2.863 | 2.924 uniform, 2.652 the targets' own entropy |
| Top move agreement | 23.3% | |
| Value log loss | 0.406 | 0.693 an even chance |
| Value calibration error | 0.008 | |

The policy learned little because there was little to learn: UCB1's visits at 2,000 simulations
are nearly flat. It prefers the centre early (`d4` 0.67 logits, `a1` −0.52 in the first 7 plies)
and the edges late, and weighs a square's gain by at most 0.06 logits a point. The value's slope
is 0.1 to 0.2 logits a half-point of margin from ply 6 to 40, rising to 0.5 at the last ply, and
its intercept changes sign with the side to move: being to move is worth 1 to 2.5 logits from
ply 6 to 20.

Before the gate, PUCT's constant was screened with a copy of `g000` made the same way outside the
run, which turned out the same parameter for parameter: 200 games each at 100 ms against
playouts on the shuffled `development-v2` book, nothing in the ledger.

| c | Wins | Mean points, PUCT against playouts |
|---:|---:|---:|
| 0.5 | 2 of 200 | 100.5 against 114.0 |
| 1 | 1 of 200 | 99.9 against 113.8 |
| 2 | 2 of 200 | 101.5 against 116.2 |

The screen could not separate them, so the run kept 1, the engine's default. A loss this large
could have been a sign error, so the net at c 1 also played 100 games each against two weaker
opponents on the same book: it beat the greedy engine 99 to 1, and scored 35.0% against minimax
with the `static` evaluator (95% interval 20.2% to 51.8%). It plays sensibly, a little below a
margin evaluator. Its value's orientation agrees: the slopes are positive at every ply from 5 on.

The gate (build `000261-f857c808614c`, `holdout-v2`, 100 ms, 6 workers, alternative 20
normalized Elo) decided `accept_null` after 70 games, 0 to 70, mean points 99.5 against 112.7.
It is in `eval/results.csv` with kind `mcts-training-gate`, and the net in `models/` and
`models/mcts-index.csv`. Against minimax with `run2/g000`, 200 games at 100 ms on `holdout-v2`,
it lost all 200 (mean points 108.6 against 144.5); playouts scored 27.0% there.

The net is not slower than playouts. Searching 6 positions from the empty board to ply 20 for
100 ms each on the gate's build, it ran 72,000 to 103,000 simulations where playouts ran 63,000
to 92,000, its tree was at most 40% full, and its principal variations were 14 to 16 moves deep.
Nor is its value miscalibrated on average (0.008). It knows little where its searches look. Its
value log loss on the test split by ply, against the best value that knows only the ply:

| Plies | Share of positions | g000 | Ply only | Gain |
|---|---:|---:|---:|---:|
| 0–5 | 9.2% | 0.680 | 0.671 | −1% |
| 6–11 | 12.8% | 0.662 | 0.684 | 3% |
| 12–17 | 12.6% | 0.549 | 0.678 | 19% |
| 18–23 | 12.9% | 0.428 | 0.682 | 37% |
| 24–29 | 12.5% | 0.355 | 0.684 | 48% |
| 30–35 | 13.0% | 0.297 | 0.682 | 56% |
| 36–41 | 12.7% | 0.250 | 0.679 | 63% |
| 42–48 | 14.5% | 0.145 | 0.684 | 79% |

The ply-only value is fitted on the test positions themselves, a generous reference. The
headline 0.406 comes from the late game, when the stones on the board nearly decide the result
and the margin shows it; in the first 12 plies the margin is a few points either way and says
nothing more than whose turn it is. A search of an opening ends most of its simulations there, so
it ranks moves by the points they score soon, as a greedy player with lookahead would, and cannot
see a stone that scores nothing now but starts a line that will. A playout's error is noise,
which 60,000 of them average away; the net's is the same blind spot at every leaf, which more
simulations repeat. How much of the early loss a value could remove is measured in the entry
above. The script and positions are in `build/mcts-pipeline/diagnosis/`.

Conclusion: `g001` and `g002` were not started, by the owner's rule to stop after a lost gate.
A chain that starts from playouts can climb only once its first net beats them, so the next net
needs a value that sees what a playout sees: lines that will grow. Candidates, not yet chosen: a
value that reads line patterns, such as minimax's `pattern-gain` inputs (minimax's net as UCB1's
value scored 32.0% against minimax with `run2/g000`, where playouts scored 27.0%); a net value
mixed with a playout's result; or a larger policy and value net. The screen, the probes, and
their logs are in `build/mcts-pipeline/screen/`, and the match with minimax in
`build/mcts-pipeline/step5/`.

## 2026-12-09: why did MCTS's release and debug builds search differently?

Fused multiply-adds. The release build is compiled for this processor (`-march=native`), and
Clang used its fused multiply-add, which rounds `a * b + c` once instead of twice, in 7 places of
the MCTS search: selection's `mean + c * sqrt(ln N / n)` and the net value's win chance. The
debug build cannot use it. A difference in the last digit decides only between two moves whose
values agree to the last digits, but from then on every simulation differs, so the two builds
grew different trees, as two seeds do. Minimax is not affected: its search and nets are integer
arithmetic.

Each value searched 63 positions (the empty board, after `d4 c3`, after 16 moves, and 60 openings
of `holdout-v2` of 2 to 14 plies) with seeds 1 and 2 at 20,000 simulations, and the first three
again with seeds 1 to 8 at 100,000: 150 searches. With the net value, release and debug
differed in 11, all from the empty board (10) or after `d4 c3` (1), none in the openings, and
each pair chose the same move. With random playouts none differed. The likely reason: after `d4`
the replies `d3`, `c4`, `e4`, and `d5` are mirror images that the net scores the same, so their
sums differ only in the last digits, while playouts score 0, ½, or 1, whose sums are exact. From
the empty board at 100,000 simulations, the win rate release reported ranged over the 8 seeds
from 0.655 to 0.751 (mean 0.703) and debug's from 0.643 to 0.726 (mean 0.688): the means differ
by less than the standard error of their difference (0.016), so neither build was more
optimistic.

Compiling the MCTS library with `-ffp-contract=off` removed all 7, and release and debug then
agreed on all 300 searches. It cost no speed. In one-second searches where both builds grow the
same tree (playouts, and the net after `d4 c3` and after 16 moves), the median speeds of 8
alternating rounds were within 0.2%. From the empty board with the net the trees differ, and
speed follows the tree: 0.23 to 0.34 million simulations a second over 24 seeds in either build,
the build without fused multiply-adds at 0.999 of the other's on average (median 1.002, faster
for 13 of the 24 seeds).

The same timings showed what `c` does to the net value's speed: at 0.5 it runs 0.27 to 0.30
million simulations a second in the opening, at √2 0.72 to 0.77 million. At 0.5 the tree of an
opening position grows 26 to 34 moves deep in one second (11 to 12 at √2), and each simulation
compares the moves of every node on its way down. After 16 moves the two are close (0.88 and
0.92 million).

The `mcts-gate` of build `000255-de17a2b1bc99` (without fused multiply-adds) against
`000254-f3194cfe52ac`, both with the net value, at 100 ms on the shuffled `holdout-v2` book with 6
workers, played all 2,000 games without a decision: 1,002 to 998, 50.1% (95% interval 49.8% to
50.5%). In 998 of the 1,000 opening pairs each build won one game, so the two played practically
the same games and the side the opening favored won; the other 2 pairs went to the new build
twice. The net value's play at 100 ms changes little from run to run, which leaves a gate between
two nearly equal versions of it little to measure. Against minimax with `run2/g000`, 200 games on
the same book, the new build scored 30.0% (21.9% to 36.8%), where the screen at 0.5 on
`000249-1b42802ca934` scored 32.0%.

## 2026-12-09: which exploration constant does MCTS keep?

0.5, for both values: it beat √2 in a gate with random playouts, and with the net value no
constant from 0.25 to √2 stood out. With the net, MCTS still loses about two thirds of its games
to minimax with the same net.

The first `mcts-gate` (`docs/evaluation.md`, MCTS Gates) played `--exploration 0.5` against the
default √2 on build `000249-1b42802ca934`, both with random playouts and the win objective, at
100 ms on the shuffled `holdout-v2` book with 6 workers and the alternative at 20 normalized Elo.
It decided `accept_alt` after 164 games: 107 to 57, 65.2% (95% interval 55.7% to 75.0%), an
estimated 135 normalized Elo. The default is 0.5 since.

The net value was screened against minimax with `run2/g000`, the net it judges by, 200 games
each at 100 ms on the same book and build, nothing in the ledger:

| c | Score | 95% interval |
|---:|---:|---:|
| 0.25 | 33.0% | 24.6% to 40.7% |
| 0.5 | 32.0% | 23.6% to 39.8% |
| 1 | 28.5% | 20.4% to 35.5% |
| √2 | 29.5% | 21.2% to 37.1% |

Against the same minimax, random playouts scored 23.0% (15.0% to 31.0%) at √2 and 27.0% (19.0%
to 34.1%) at 0.5. Against minimax with `run1/g000`, the net value at 0.5 scored 79.0% (70.9% to
86.9%), where playouts at 0.5 scored 69.0%. A playout's 0-or-1 result is noisy, so too little
exploration settles on a lucky move, which fits 0.25's fall to 45.5% with playouts; the net's
chances are smooth, and the constant mattered little. Conclusion: keep 0.5 for both values; the
net value's gate against playouts is the next step when it is taken up.

## 2026-12-09: where does the net's score differ from the games' results?

In the first two moves after a 2-move opening, by far; after that by at most 1.6 half-points on
average, with the side to move rated too high early and Player 1 too high later.

In the 2,000 games of the win-chance fit (the previous entry), Player 1 won 51.1% and finished
0.06 half-points ahead on average. Were the net's score the expected final margin, its mean for
Player 1 would match that at every stage. Means in half-points, for Player 1:

| Empty squares | To move | Net's score | Final margin | Difference |
|---:|:--|---:|---:|---:|
| 47 | Player 1 | −17.07 | +1.92 | −19.00 |
| 46 | Player 2 | +14.84 | +1.92 | +12.92 |
| 45 | Player 1 | +1.00 | +0.26 | +0.74 |
| 44 | Player 2 | −0.33 | +0.26 | −0.59 |
| 33 | Player 1 | +0.73 | +0.06 | +0.67 |
| 32 | Player 2 | −0.63 | +0.06 | −0.69 |
| 21 | Player 1 | +1.67 | +0.06 | +1.61 |
| 20 | Player 2 | +1.25 | +0.06 | +1.19 |
| 10 | Player 2 | +1.03 | +0.06 | +0.96 |
| 3 | Player 1 | +0.38 | +0.06 | +0.32 |
| 2 or fewer | | +0.06 | +0.06 | 0 |

The rows at 47 and 46 come from the 26 games that opened with 2 moves, of which Player 1 won 73%:
there the net rates the side to move 13 to 19 half-points too low, and by 44 empty squares it is
close again. Why is not known; one guess is that its training data holds few or no positions that
early. From 45 to about 28 empty squares the difference changes sign with the side to move, a
tempo effect that the curve's side-to-move offset absorbs; from about 26 down it is positive for
both sides, the curve's Player 1 offset. Right after the opening the net is close to even on
average (−0.24 half-points), so Player 1's edge at the handicap of 5.5 from the empty board does
not explain the drift by itself. These errors depend only on the stage and the side to move, so
they cancel where minimax compares positions at one depth; MCTS compares leaves at different
depths, which is why its curve has the offsets. The early error reaches MCTS in the first moves
from a 2-move opening (64 of the 4,006 `holdout-v2` openings) or from the empty board. Nothing
was changed for it.

## 2026-12-09: how should MCTS explore, and how sure is a net score?

MCTS with random playouts explores too much at UCT's √2, and the net's score turns into a chance
of winning by a curve whose steepness changes over the game.

The exploration constant was screened with random playouts and the win objective against minimax
with `run1/g000`, 200 games each at 100 ms on the shuffled `holdout-v2` book (build
`000246-6e1ee78d9f5a`, nothing in the ledger):

| c | Score | 95% interval |
|---:|---:|---:|
| 0.25 | 45.5% | 34.6% to 56.6% |
| 0.5 | 69.0% | 59.8% to 78.1% |
| 1 | 63.0% | 51.6% to 73.8% |
| √2 (the default) | 57.5% | 47.6% to 67.3% |
| 2 | 54.0% | 44.0% to 63.9% |

The intervals overlap, but the scores fall on both sides of 0.5.

For the net as a node's value, minimax with `run2/g000` played 2,000 games at 100,000 positions
a move from shuffled `development-v2` openings. Each position after the opening with 3 or more
empty squares was scored by the net and paired with whether the side to move won; 1,600 games
were fitted and 400 held out (`tools/mcts_win_chance.py`). Held-out log loss of the chance the
side to move wins:

| Curve | Log loss |
|---|---:|
| No score, an even chance | 0.6931 |
| One logistic scale for every position | 0.4164 |
| Scale quadratic in the number of empty squares | 0.3942 |
| That, with a side-to-move and a Player 1 offset, each linear in it (kept) | 0.3883 |
| A free scale and offset for each number of empty squares (86 numbers) | 0.3853 |

The scale (the score at which the chance reaches about 73%) is 0.7 half-points at 3 empty
squares, 2.6 to 2.8 from 30 to 35, and 1.9 at 45. The free fit's offsets change sign from one
move to the next, so the net's errors depend on who is to move. In the kept curve the side to
move's offset is about 0 up to 20 empty squares and 0.5 to 0.8 half-points from 30 up, and
Player 1's is about 0.5 half-points up to 20 and reaches 0 at 35: the net rates the side to move
too high early in the game and Player 1 too high later. Smooth curves without those offsets
cannot follow them. A cubic or quartic scale fitted no better on held-out games and
turned away from the data beyond 45 empty squares, which the games never reached and MCTS
searches from the first move. The kept curve's predictions in fifths, against the held-out
outcomes: 0.068 against 0.067, 0.300 against 0.277, 0.501 against 0.482, 0.702 against 0.712, and
0.930 against 0.942.

With that curve the net value runs 0.65 to 0.79 million simulations a second, as random
playouts do, and its margins span about 100 half-points where playouts' span about 600.
Conclusion: gate c = 0.5 against √2, then the net value against playouts, then screen c again
for the net value, whose means differ less than playouts' 0-or-1 results.

## 2026-12-09: how strong is MCTS with random playouts?

Between minimax with no net and minimax with the oldest net, and stronger with the win
objective than with the margin objective. `poe2_mcts` as first built (`docs/mcts.md`: UCT with
an exploration constant of √2, one node added per playout, uniformly random playouts to the end
of the game, about 0.7M playouts a second) played opponents of rising strength. Every engine
came from the release build of `000246-6e1ee78d9f5a` (0.11.0 with the MCTS engine). The games
used the shuffled `holdout-v2` book, 6 at a time, and nothing was recorded in the ledger. The
handicap of 5.5 points means no game is drawn, so a score is the share of games won.

Against random legal moves and the greedy engine, 100 games each at 100 ms a move, both
objectives won every game. Against minimax, 200 games each:

| Minimax with | Objective | 100 ms | 95% interval | 1 s | 95% interval |
|---|---|---:|---:|---:|---:|
| `static` evaluator | win | 99.5% | 94.2% to 100% | 97.5% | 91.7% to 99.7% |
| `static` evaluator | margin | 95.0% | 88.8% to 98.7% | 89.0% | 79.1% to 95.8% |
| net `run1/g000` | win | 57.5% | 47.6% to 67.3% | 52.0% | 42.2% to 61.8% |
| net `run1/g000` | margin | 34.5% | 24.1% to 45.5% | 23.0% | 14.6% to 32.0% |
| net `run2/g000` (0.11.0's) | win | 23.0% | 15.0% to 31.0% | 24.5% | 16.6% to 31.8% |
| net `run2/g000` (0.11.0's) | margin | 4.5% | 1.1% to 10.7% | 6.5% | 2.1% to 13.0% |

The win objective beat the margin objective 165-35 at 100 ms (82.5%, 95% interval 74.4% to
89.9%) and 183-17 at 1 s (91.5%, 84.7% to 96.6%).

- The win objective wins narrowly and loses by more. Against either net its median winning
  margin is 0.5 to 1.5 points (0.5 is the smallest a game can end with) and its median losing
  margin 5.5 to 7.5. The margin objective loses by less (medians 3.5 to 4.5) but loses many
  more games. Against the `static` evaluator it wins by more (median 13.5 points at 100 ms,
  against 5.5) and still wins fewer games.
- Ten times the time did not clearly move the win objective against any minimax opponent: each
  score at 1 s is inside the interval of the same match at 100 ms. Minimax gains from the time
  too, so this shows that the two gain about alike, not how much either gains. The margin
  objective scored 6 to 11.5 points less at 1 s in three of its four matches, including against
  the win objective; no single drop is clear at 200 games.
- The margin objective divides margins by the range of final margins the search has seen, and
  random playouts end far apart: after `d4 c3 e5 b2 f6 c5` the range is 586 half-points after
  70,000 playouts (-279 to 307) and 642 after 700,000, while the chosen move's mean margin is
  about 25. If the means of the root's moves differ by tens of half-points, the exploration
  term weighs far more than it does with win rates, and the search goes wider and less deep.
  Those means were not measured, so this is untested.

Conclusion: random playouts beat minimax without a net but not minimax with either net tried,
and with margin as its objective MCTS loses games it could win. The next step in the owner's
order is the `pattern-gain` net as a node's value; how margins are scaled needs a fresh look
then. The logs and per-game records are in `build/mcts-v0/matrix/`, and each log names its run
folder under `build/eval/runs/`.

## 2026-12-08: can the browser package search on 256 threads, with tables up to 2048 MiB?

Yes. What stops a site is Firefox's limit of Workers per site, not the engine, and only on a
machine that reports more than about 128 logical processors. WebKit never reports more than 8.
Measured with the harness's `processors` query, which makes the package read 256 logical
processors on the development machine's 16.

- Firefox lets a site have 512 Workers (`dom.workers.maxPerDomain`) and queues any past that until
  another ends. An engine with n threads has n − 1. A Worker that `dispose()` ended still counts
  for a few milliseconds. In Firefox 162, a third engine of 256 threads beside two others waited
  and loaded 265 ms after one of them was disposed. Four rounds of creating and disposing two
  engines of 256 threads and one of 2 (512 Workers with the harness's own) loaded each round
  without a pause. The browser check passes on 256 threads.
- Firefox 152, 153.0, and 153.9 ESR freeze the thread that created a queued Worker when that
  Worker starts. That is the page, or the site's Worker that holds the engine, and it never
  answers again. Firefox 154, 155, and 162 do not. Shown without the engine, with module and
  classic Workers and the limit set to 8, in Playwright's Firefox 153 and in Mozilla's builds.
  In those versions a queued Worker that starts registers with the developer tools' debugger,
  and its parent waits for that (`WorkerPrivate::EnableRemoteDebugger`). Firefox 154 changed
  that registration (bug 1944240). Turning the setting it added,
  `dom.worker.remoteDebugger.enabled`, on in 162 does not bring the freeze back, so the fix is
  not the setting alone. That cause is read from the source and was not traced further.
- WebKit reports 8 logical processors on a machine of 8 cores or more and 4 on a smaller one
  (`NavigatorBase::hardwareConcurrency`), so an engine there never has more than 8 threads. On 4
  and 8 threads the first search after `createEngine` is as fast as the later ones, in 0.9.0 and
  now. When the threads take every processor or more, the first two timed searches of 200 ms
  after `d4 c3` are slow:

  | Threads | 1st search | 2nd | Later |
  |---:|---:|---:|---:|
  | 16 | 8.6M/s | 43.4M/s | 35M/s to 40M/s |
  | 64 | 1.5M/s | 9.8M/s | 30M/s to 41M/s |
  | 256 | 1.1M/s | 6.9M/s | 30M/s to 43M/s |

  Waiting 3 s after `createEngine` changed nothing. With WebKit's WebAssembly interpreter off
  (`JSC_useWasmIPInt=0`), the second search is at full speed on 64 and 256 threads. So the
  helpers start out interpreted, and with every processor busy their code is compiled late. The
  first search on 256 threads stays slow without the interpreter (0.11M/s), and that part is
  unexplained. Chromium 151 and Firefox 162 search at full speed from the first search on 256
  threads.
- Each helper uses about 1.1 MiB of the 2 MiB that `createEngine` sets aside for it, measured in
  Node on 64 and 256 threads. Of the most memory that can be given, an engine with a 2048 MiB
  table, both boards, and 256 threads needs 2,378 MiB of 2,638.
- Natively, a 2048 MiB table gave nothing over 1024 MiB in searches of 30 s over the 30 positions
  of the entry of 2026-12-06. 1024 MiB is faster than 64 MiB to the deepest depth 64 MiB reached:
  1.39 times on 1 thread (95% interval 1.28 to 1.50) and 2.22 on 8 (1.91 to 2.55). 2048 MiB
  against 1024 is 0.99 (0.94 to 1.05) and 1.06 (0.94 to 1.18). Positions that end within the
  search end 4 to 8% later with either large table than with 64 MiB, since a larger table is
  slower per position. One thread fills about 190M positions in 30 s and 8 threads 1.3G, and a
  browser searches about 0.7 of the native engine's positions. So 2048 MiB can help only in
  searches of minutes on many threads, which were not measured. It costs a search with a smaller
  table nothing: one thread is as fast as in 0.9.0 in Chromium, Firefox, WebKit, and Node.

## 2026-12-08: how large should the browser package's table be?

64 MiB, the native engine's size, where it was 16 through 0.8.0. The size matters from 4 threads
on and, on one thread, in searches longer than a few seconds, and it was hiding in a comparison:
the browser package's threads looked slower to a depth than the native engine's (2.3 to 2.6
times one thread on 8 threads against 3.2) only because the package's table was 16 MiB and the
native engine's 64. Time to
the deepest depth one thread reaches in 2,000 ms and to the exact result, geometric mean over
the 30 positions of the entry of 2026-12-06 (the exact result over the 10 where one thread
reached it), each against one thread with 16 MiB:

| Threads | Table | Native depth | exact | Chromium depth | exact | Firefox depth | exact | WebKit depth | exact |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 MiB | 0.93 | 1.06 | 0.97 | 1.11 | 0.97 | 1.09 | 0.96 | 1.08 |
| 2 | 16 MiB | 1.40 | 1.66 | 1.48 | 1.67 | 1.48 | 1.65 | 1.42 | 1.59 |
| 2 | 64 MiB | 1.44 | 1.75 | 1.46 | 1.77 | 1.53 | 1.77 | 1.47 | 1.80 |
| 4 | 16 MiB | 2.04 | 2.76 | 2.09 | 2.94 | 2.09 | 2.78 | 2.03 | 2.58 |
| 4 | 64 MiB | 2.19 | 3.21 | 2.17 | 3.22 | 2.19 | 3.10 | 2.11 | 2.86 |
| 8 | 16 MiB | 2.50 | 3.99 | 2.43 | 4.36 | 2.63 | 4.27 | 2.34 | 3.73 |
| 8 | 64 MiB | 2.96 | 5.05 | 3.05 | 4.94 | 2.87 | 4.49 | 2.79 | 4.38 |

- Like for like the browsers' threads gain what the native engine's gain. The package of 9bd6657
  in a Worker of an isolated page, Firefox a Mozilla build of 153; the native release build with
  `TIMING_HASH_MB` in `build/threads/timing`.
- One run each, and runs differ: two more runs of Chromium with 16 MiB gave 2.61 and 2.62 on 8
  threads and 4.31 and 4.22 to the exact result, one more of Firefox 2.57 and 4.11, and one more
  of WebKit 2.39 and 3.82.
- With 64 MiB, 8 threads reach a depth a tenth to a fifth sooner than with 16 MiB and 4 threads a
  few percent sooner, and the exact result comes 5 to 27% sooner on every number of threads. One
  thread reaches a depth 3 to 7% later with the larger table, since it searches fewer positions
  a second in it (natively 7.30M against 7.88M after `d4 c3`).
- 256 MiB gave Chromium no more than 64: 0.96, 1.47, 2.19, and 3.04 to a depth on 1, 2, 4, and 8
  threads, and 1.07, 1.84, 3.28, and 4.83 to the exact result. Natively 512 MiB gave no more
  than 64 on 8 threads either (2026-12-06).
- One thread turns with the length of the search, since a search fills 16 MiB within a second.
  Over the same 30 positions, to the deepest depth one thread reaches with both tables within
  the time, 64 MiB is 0.97, 0.96, and 0.98 times as fast as 16 MiB in searches of 500, 1,000,
  and 2,000 ms in Chromium, and 1.02 and 1.14 times as fast in searches of 5,000 and 10,000 ms,
  where it is sooner in 17 of the 20 positions not near the end of the game (the other 10 end
  within 0.3 s), and 1.10 times as fast to the exact result. Natively 0.91, 0.92, 0.91, 1.03,
  and 1.12, and 1.06 to the exact result. To depth 10 after `d4 c3` the larger table needs
  61.1M positions and the smaller 81.5M. Threads were not timed in searches over 2,000 ms.
- Positions a second with 64 MiB after `d4 c3`: on one thread 5.02M in Chromium, 5.04M in
  Firefox, and 5.13M in WebKit (5.40M, 5.38M, and 5.38M with 16 MiB), which is 1.03 to 1.06
  times 0.8.0 in Chromium and WebKit, 1.18 in Firefox, and 1.03 to 1.09 in Node; natively
  7.29M, 13.37M, and 24.91M on 1, 2, and 4 threads (7.90M on one with 16 MiB), so a browser
  searches 0.69 to 0.70 of the native engine's positions on one thread, as with 16 MiB.
- With 64 MiB, against one thread with 64 MiB, 2, 4, and 8 threads reach a depth 1.60, 2.23, and
  3.09 times as fast in Chromium (the exact result 1.74, 2.84, and 4.45), 1.56, 2.29, and 3.02
  in Firefox (1.71, 2.96, and 4.15), and 1.48, 2.23, and 2.99 in WebKit (1.60, 2.67, and 4.07).
- To a fixed depth the two tables return the same moves and evaluations: of 65 requests, 9
  differ in the positions searched and 3 in the length of a principal variation. With
  `hashMb: 16` the package returns what 0.8.0 returned (66 requests, 188 progress reports).
- The owner chose 64 MiB for the package's default on 2026-12-08, on every number of threads, so
  that the package and the native engine have one default. One thread in a search under about
  3 s reaches a depth 2 to 4% later for it, and everything else comes sooner. The engine's
  memory is 80 MiB instead of 32, and `createEngine` takes about 15 ms longer, since the engine
  clears the table (9, 24, and 79 ms in Node with 16, 64, and 256 MiB; `reset()` 0.3, 2, and
  9 ms) ([wasm.md](wasm.md#speed)).

## 2026-12-07: why does a thread search fewer positions in WebKit and Firefox?

Mostly because of the table's atomic accesses, of which there were many. In the package of
81ee353, each of 2 threads searched 0.91 of one thread's positions a second in Chromium 151, as
natively (0.88), but 0.81 in WebKit 26.5 and 0.79 in Firefox 153 (a Mozilla build started
without remote control); each of 4 threads 0.86 to 0.88, 0.76 to 0.78, and 0.78 (0.83 natively).
Threads that search together read and write the table under a sequence lock, and they read an
entry as seven atomic loads, one a field, and wrote it as seven atomic stores: a probe took up
to 16 atomic accesses and a store up to 24. WebAssembly's atomics are all sequentially
consistent. x86-64 makes an acquire load and a release store plain moves, so natively those
accesses cost nothing extra, while WebKit's optimizing compiler, as its source is today, makes
an atomic store an exchange and marks an atomic load as a fenced access, and SpiderMonkey asks
for a store-load barrier after every atomic store, which x86 gives only with a fence or a locked
instruction. The table now reads and writes an entry as three 64-bit words, the key's two and
its last eight bytes (score, depth, move, flags, and search), under the same lock, so a probe
still never accepts an entry another thread was writing. A probe loads a slot's second key word
only when the first matches and the third word only for its own key, so it takes at most 8
atomic accesses, and 3 for most misses; a store takes at most 12. On 2 and 4 threads WebKit
searches 10 to 12% more positions a second, Firefox 5 to 9% more, and Chromium 2% more; one
thread and the native engine are unchanged.

The stores that remained cost Firefox most. SpiderMonkey compiles a WebAssembly atomic store for
x86-64 as a move followed by `mfence`, and an atomic exchange as one `xchg`
(`MacroAssembler::memoryBarrier` and `wasmAtomicExchange64`, as its source is today); WebKit
already makes the store an exchange (`emitAtomicStoreOp`). So the WebAssembly build now stores
the table's words, an entry's three and the bucket's sequence, with an exchange whose result it
drops, and the native build keeps the release store, a plain move, which an exchange is not.
Against the three-word package, each engine file in its own Firefox session and two sessions
each, 2 threads searched 10.0M to 10.2M positions a second where they had searched 9.0M to 9.1M
(11% more) and 4 threads 19.1M to 19.3M where 17.4M to 17.7M (9% more), and one thread the same.
Chromium and WebKit, nine searches interleaved, searched between 0.5% fewer and 1.8% more on 1,
2, and 4 threads. A test of the package fails when the engine file has no 64-bit exchange, which
only the table makes, because a compiler that turned them back into stores would show in nothing
but Firefox's speed on threads. With both changes each of 2 and 4 threads searches 0.93 and 0.88
of one thread's positions a second in Chromium, 0.94 and 0.89 in Firefox, and 0.91 and 0.86 in
WebKit (the package of 9bd6657, after `d4 c3`), and natively 0.89 and 0.84 with the same 16 MiB
table.

Measured with experiment builds, never committed, in the harness of the entries below: a Worker
of an isolated page, positions searched in 1,000 ms after `d4 c3` and from 10 stones (`a1 g7 d4
b6 f2 c3 e5 d2 d6 b4`), median of seven searches, each on a new engine. One thread running the
threads' code without helpers (the shared table operations, the busy positions, and the stop
checks), against one thread of 81ee353, which runs none of it:

| One thread with the threads' code | Chromium | WebKit | Firefox |
|---|---:|---:|---:|
| 81ee353 | 0.94 / 0.95 | 0.85 / 0.85 | 0.79 / 0.79 |
| slots read and written without atomics | 0.99 / 0.99 | 0.97 / 0.97 | 0.93 / 0.92 |
| the unshared table operations instead | 0.99 / 0.99 | 0.98 / 0.99 | 0.99 / 0.99 |
| three words (now; a second run) | 0.99 / 0.98 | 0.93 / 0.94 | 0.86 / 0.87 |

On threads, positions a second of 81ee353, and what each variant adds (the three-word rows are
from the second run, against 81ee353 in it):

| | Chromium | WebKit | Firefox |
|---|---:|---:|---:|
| 2 threads, 81ee353 | 9.75M / 9.83M | 8.80M / 8.89M | 8.45M / 8.40M |
| slots without atomics | +5.1% / +4.7% | +16.2% / +16.6% | +14.7% / +15.5% |
| unshared operations | +6.4% / +5.9% | +16.9% / +17.9% | +22.1% / +24.2% |
| three words (now) | +2.4% / +2.1% | +9.9% / +11.4% | +7.0% / +8.7% |
| 4 threads, 81ee353 | 18.55M / 18.80M | 16.58M / 17.10M | 16.69M / 16.75M |
| slots without atomics | +4.5% / +5.4% | +15.6% / +16.0% | +9.6% / +11.0% |
| unshared operations | +5.0% / +6.1% | +18.2% / +17.8% | +18.2% / +19.3% |
| three words (now) | +2.0% / +1.8% | +10.4% / +11.5% | +5.2% / +5.7% |

- The helpers search as fast as the calling thread: counted alone, the calling thread searched
  0.99 to 1.00 of an equal share of the positions on 2 and 4 threads in all three browsers. What
  a thread loses is in the code every thread runs, not in the Workers.
- Slots without atomics are a data race, and the unshared operations can read half of one entry
  and half of another, so neither is usable; they bound what fewer accesses can give. The three
  words get about two thirds of the first bound in WebKit and half of it in Firefox. Firefox also
  pays for the sequence's own accesses, 6 to 7 points of one thread against 0 to 2 in WebKit and
  Chromium. With the lock kept, the threads' code still costs one thread about 13% in Firefox,
  6 to 7% in WebKit, and 1 to 2% in Chromium.
- Time to a depth, over the 30 positions of the entry of 2026-12-06 searched for 2,000 ms, one
  run each: on 2, 4, and 8 threads WebKit reaches it 1.44, 2.05, and 2.54 times as fast as one
  thread, where 81ee353 took 1.27, 1.76, and 2.27, measured the same way the same day; Firefox
  1.31, 1.83, and 2.31 (1.14, 1.70, 2.11); and Chromium 1.45, 2.19, and 2.61 (1.48, 2.00, 2.47).
  With the exchanges too, another run each: WebKit 1.42, 2.03, and 2.34, Firefox 1.48, 2.09, and
  2.63, and Chromium 1.48, 2.09, and 2.43. Chromium searches as fast with a store as with an
  exchange, so the 2.61 and 2.43 of its 8 threads show how far two runs differ.
- Not kept: a store that writes only the third word when it replaces the entry of its own key
  (0.99 to 1.01 of three words in WebKit and Firefox), and the writer reading the slots of the
  bucket it holds without atomics: 2.0 to 2.9% more on 2 and 4 threads in WebKit (13 searches),
  -0.7 to +1.0% in Firefox and Chromium (`build/threads/native-gap/writer-reads-plain.patch`).
  It is no data race, since another writer finds the bucket taken and drops its value, and a
  probe only reads. But `std::atomic_ref` requires every access to an object to go through such
  a reference while one exists, and a probe's does while the writer reads.
- One thread runs none of this code, and its eight search functions are the same bytes in the
  engine file before and after (`wasm-dis`); of what it runs, two helpers that choose a slot
  changed, by one byte load that moved. Yet in Firefox one thread read 2 to 3% slower on the
  position of 10 stones, and not after `d4 c3`, in three sessions that had loaded both engine
  files. Loaded alone, as a site loads it, the new file searched 5.35M to 5.41M positions a
  second there over four sessions and the old one 5.38M to 5.40M over three; in a session that
  loaded twelve engine files the two searched the same (5.40M and 5.39M); and in a session of
  three files it was a copy of the old one that read low (5.32M). So a Firefox session that has
  compiled several engine files can run one of them 1 to 3% slower on some positions, and speeds
  in Firefox are compared with one engine file a session.
- Natively, one thread searches the same 61,125,638 positions to depth 10 after `d4 c3`, with
  0.04% fewer instructions and the same cycles. 2 and 4 threads search 0.3 to 1.4% more positions
  a second (16 MiB table, nine searches of 1,000 ms) and reach a depth as soon: over the 30
  positions of the entry of 2026-12-06, 1.55 and 2.25 times as fast as one thread in 2,000 ms,
  where 81ee353 took 1.53 and 2.23, and over 120 searches of 100 ms 1.49 and 2.24, where it took
  1.47 and 2.16.

## 2026-12-07: where does the browser package lose a third of native speed?

One thread of the package searched about 5.0M positions a second in Chromium 151 and WebKit
26.5 and 5.1M in Node 24, against 7.4M for the native engine built for this processor and 7.0M
built for x86-64-v2, about what a browser's code may assume, each with the package's table of
16 MiB. So the browser searched 0.68 of the native engine's positions, of which the instruction
set explains about 4 points and WebAssembly itself about 28. (This entry first set the browser
against the native engine with its default table of 64 MiB, 6.9M and 6.5M, and so said a
quarter: the native engine searches about 8% more positions a second with 16 MiB.) The search is
the same: to depth 9 after `d4 c3` with a 16 MiB table, both visit 21,420,047 positions. What
this entry and the one above changed did not move that share, because the source changes sped
up the native engine as well: with them one thread searches 5.4M in the three browsers and 7.9M
natively (7.5M for x86-64-v2), again 0.68 and 0.72.

WebAssembly runs more instructions at the same rate. Counted with `perf stat` on one core, the
x86-64-v2 build ran that search in 55.1 billion instructions and 16.5 billion cycles, Node 24.20
in 78.1 and 23.5 billion (0.3 and 0.2 of them Node's start-up): 1.42 times the instructions, 3.3
a cycle in both, and 115 against 120 million mispredicted branches. Where the cycles go, a
position, from AMD's instruction-based sampling of user code (`perf record -e
ibs_op/swfilt=1/`, which has no skid; ordinary sampling, which lands after the instruction, made
some functions look three times as costly as native), with Node's code named through
`--perf-prof`:

| Function | Native | WebAssembly | Ratio |
|---|---:|---:|---:|
| evaluation, with the layer | 279 | 356 | 1.28 |
| `negamax` | 111 | 171 | 1.54 |
| `MoveGains::advance` | 96 | 153 | 1.59 |
| `PositionSymmetryTracker::preview_move` | 34 | 65 | 1.90 |
| `Position::make_move_unchecked` | 39 | 59 | 1.52 |
| `ScoreGainMovePicker::next` | 41 | 55 | 1.36 |
| `Position::unmake_move` | 22 | 37 | 1.71 |
| the move picker's constructor | 18 | 24 | 1.32 |
| `TranspositionTable::slot_for` | 12 | 18 | 1.58 |
| `memory.copy` and `memory.fill` (C functions of Node's V8) | 0 | 11 | |
| the rest | 9 | 30 | |
| all | 661 | 980 | 1.48 |

No one function holds the gap: every one costs 1.3 to 1.9 times as much. Sorted by kind, the
extra 1,124 operations a position are mostly stores (+232), loads (+213), lea address arithmetic
(+183), spills and reloads of V8's frame (+179), register moves (+176), arithmetic (+173), and
stack checks (+47), less 74 arithmetic operations on memory, which native code does in one
instruction (`add WORD PTR [r13+r8*2+0x40], dx`) and V8 as a load, an add, and a store. Reading
V8's code for the hot functions (`--print-wasm-code`) gives the causes:

- V8's WebAssembly functions keep no register for their caller: `advance` uses `rbx`, `r12`,
  `r14`, and `r15` and saves none, so a caller spills whatever lives across a call, and the
  search makes several calls a position.
- An address is a 32-bit offset added to the memory's base, so a scaled index or a table's
  address takes its own `lea`, shift, or `movl`, where native code folds it into the operand.
- What has its address taken lives in the module's own stack in linear memory, reached through
  the `__stack_pointer` global: the evaluation sets up 48 and 208 bytes there at every call, and
  reads and writes there what native code keeps in registers or on the machine stack.
- A stack check at every function entry and loop head (`cmp rsp, [r13-0x60]`).
- `memory.copy` and `memory.fill`, for blocks above 64 bytes, are calls to C functions in Node
  24's V8 (4.3 ns for 98 bytes, against 2.1 ns for the same copy as loads and stores in a
  microbenchmark); how Chromium, WebKit, and Firefox compile them was not looked at.

Not causes: bounds checks, which V8 leaves to the processor's guard pages
(`--no-wasm-bounds-checks` changed a depth-9 search by about 1%, within the rounds' spread);
atomic or thread-local accesses, of which the one-thread search's functions have none;
indirect calls, of which the hot functions have none; and warming up (`--no-liftoff`, which
compiles everything optimized first, changed 4.4 s by under 1%). Turning off V8's stack checks
(`--no-wasm-stack-checks`) gained under 1%.

Playwright's Firefox runs WebAssembly with its baseline compiler only, at 0.8M a second: with the
baseline compiler turned off it has no compiler at all. A Mozilla build of Firefox 153 started
headless without remote control (`build/threads/native-gap/ffspeed.sh`) uses its optimizing
compiler and searched 4.8M, about as fast as Chromium. The options below are judged on that
Firefox; the baseline compiler's numbers are given too, since a page runs the baseline code
until the optimizing compiler has finished.

Options of the build, each against the package before it, positions a second, median of 13
searches of 1,000 ms on new engines, interleaved (in brackets, a second run of 9 searches); the
browsers' second position is `a1 g7 d4 b6 f2 c3 e5 d2 d6 b4`, Node's `g7 c1 a7 g4 g6 a1 e5 c2 c7
a4`:

| Option | Position | Chromium | WebKit | Node | Firefox | Firefox baseline |
|---|---|---:|---:|---:|---:|---:|
| copies of up to 32 stores inline | after `d4 c3` | +0.2 (+0.4) | +2.0 (+0.9) | +1.0 (+1.6) | +4.5 (+5.6) | -1.0 (-2.3) |
| | second | -0.2 (-0.1) | +1.9 (+1.6) | +3.2 (+2.0) | +4.7 (+4.7) | 0.0 (-0.4) |
| `-msimd128` on every file | after `d4 c3` | +1.2 (+0.7) | +1.9 (+3.1) | +1.6 (+1.1) | +2.4 (+1.5) | -0.7 (0.0) |
| | second | +0.6 (+0.7) | +2.5 (+1.3) | +0.7 (+1.3) | +1.6 (+1.0) | -1.0 (-2.5) |
| LLVM's inlining threshold 500 | after `d4 c3` | +1.8 (+2.2) | -0.6 (-1.0) | +2.8 (+2.6) | +1.9 (+3.0) | +1.8 (+2.1) |
| | second | +1.8 (+2.3) | -1.3 (+0.3) | +1.8 (+2.9) | +1.7 (+1.5) | +0.7 (+3.4) |

- Copies inline: `-mllvm --max-store-memcpy=32` and the same for `memmove` and `memset`, at the
  link, where link-time optimization generates the code. LLVM's limit for WebAssembly is 8 stores
  of 8 bytes, and the search copies 98 bytes in `MoveGains::advance` and 144 in `negamax` for
  each position it visits and clears 206 in each move picker; 255 of the file's 737
  `memory.copy` and `memory.fill` go. Kept. Chromium gains nothing from it, so its V8 may copy
  small blocks inline where Node's calls out (not checked). The engine file grows from 807,528
  to 851,602 bytes (187,196 compressed) and the package to 2,912,321 bytes packed.
- `-msimd128` on every file, compiler and link, which the engine file needs for the layer
  already: with copies inline, LLVM then copies and clears with 16-byte vector loads and stores,
  half the instructions. Alone it gained nothing (the entry below). Kept, although Firefox's
  baseline compiler loses up to 2.5% with it. The engine file grows to 866,012 bytes (188,587
  compressed) and the package to 2,913,723 bytes packed. Against 0.8.0, one thread now searches
  1.05 and 1.04 times the positions in Chromium, 1.07 and 1.05 in WebKit, 1.19 and 1.20 in
  Firefox, and 1.09 and 1.10 in Node (9 searches, after `d4 c3` and the second position).
- LLVM's inlining threshold raised from 225 to 500 (`-mllvm -inline-threshold=500`, compiler and
  link): Chromium, Node, and Firefox gain about 2%, but WebKit loses (a third run gave -0.2 and
  -0.2%), so it is not kept; the file would grow to 1,079,030 bytes. At 325 it gained nothing
  anywhere (Chromium +0.1 and +0.3%, WebKit +0.5 and -1.4%, Node 0.0 and +0.3%). Which of the
  calls it inlines carry the gain and which the loss is below.
- Not kept, each against the package before this entry, in Node: `wasm-opt -O4` on the engine
  file, 0.0 and 0.0%; `wasm-opt -O3` once more, +1.1 and +0.5%; `wasm-opt` inlining functions
  with loops up to 2,000 instructions, +1.6 and +1.8% for a file 2.3 times as large;
  `-sBINARYEN_IGNORE_IMPLICIT_TRAPS`, +0.3 and -0.1%. Non-trapping conversions and sign
  extension are on already, and with no indirect call in the search, visibility and whole-program
  devirtualization were not tried.

Then the source, one source for both builds. A change is kept if every analysis stays the same
(the comparison with 0.8.0 agrees on its 66 requests and 188 progress reports, and natively the
depth-10 search after `d4 c3` still visits 61,125,638 positions), the native release build gets
no slower, and one thread gains at least 1% in two of Chromium, WebKit, Node, and Firefox and
loses in none. Positions a second against the package before it, as above but of 13 searches (in
brackets, a second run of 13), and the native release build's instructions and cycles for that
depth-10 search (median of 5 interleaved runs; 121.28 and 45.4 billion before):

| Change | Position | Chromium | WebKit | Node | Firefox | Firefox baseline | Native instructions | Native cycles |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| changed gains' thresholds set without branches | after `d4 c3` | +1.4 (+2.9) | +2.5 (+1.8) | +2.2 (+3.1) | +1.8 (+3.0) | -0.8 (+0.3) | -1.6% | -2.4% |
| | second | +1.9 (+2.6) | +2.1 (+1.9) | +3.3 (+3.7) | +2.1 (+2.8) | +0.9 (-1.0) | | |
| three calls inlined into the search | after `d4 c3` | +4.0 (+2.8) | +2.0 (+2.9) | +1.9 (+2.3) | +3.3 (+3.0) | +2.8 (+1.8) | -3.2% | -0.9% |
| | second | +3.4 (+3.4) | +3.0 (+2.8) | +2.8 (+1.6) | +3.2 (+3.0) | +1.0 (+3.7) | | |

- `MoveGains::advance` gives each square whose gain the move may have changed its new gain, and
  sets or clears the square in the four bitboards of the squares whose gain reaches 2, 4, 8, and
  16. Written as a choice for each bitboard, that compiled to a chain of branches, which V8 joins
  with register moves at every turn of the loop. The changed squares are now cleared in all four
  first, so that each gain only sets bits, without a branch.
- `[[gnu::always_inline]]` on the move picker's constructor, `PositionSymmetryTracker::preview_move`,
  and `Position::unmake_move`, which the search calls at every node it expands or for every move
  it searches. V8 keeps no register across a call, and `preview_move` returns its 32-byte view
  through memory. Each call of the search inlined alone, on the package with the evaluation change
  below, which is not kept (9 searches, Node 7; after `d4 c3`, then the second position), with
  the native release build's instructions:

| Inlined alone | Chromium | WebKit | Node | Firefox | Native instructions |
|---|---:|---:|---:|---:|---:|
| the move picker's constructor | +1.6, +1.1 | +1.7, +1.0 | +0.9, +1.3 | +2.2, +0.4 | -2.1% |
| `PositionSymmetryTracker::preview_move` | +1.4, +0.8 | +0.2, +1.1 | +0.3, +0.7 | +1.5, +0.6 | -0.5% |
| `Position::unmake_move` | +1.2, +0.6 | +1.7, +1.6 | -0.3, +0.1 | -0.2, +0.4 | -0.4% |
| `ScoreGainMovePicker::next` | +2.0, +1.4 | +0.1, -0.6 | +0.5, +1.7 | -1.3, -1.8 | -0.7% |
| `Position::make_move_unchecked` | +1.0, -0.4 | +1.7, +0.8 | +0.1, +1.1 | +0.4, -0.5 | +0.1% |
| `MoveGains::advance` | +1.1, +0.1 | -1.2, -0.5 | -0.9, +0.7 | +0.2, -0.3 | +0.1% |
| `TranspositionTable::slot_for` | -0.6, -1.0 | -0.3, -0.4 | -0.7, -0.6 | -1.3, -1.8 | +0.5% |

  The first three lose nowhere beyond the spread of the runs and save native instructions;
  inlined together, they give the second row of the table above. The threshold of 500 inlined
  `advance`, `next`, and the picker's constructor into `negamax` and none of the others: `next`
  and the constructor carry V8's gain, and `advance` is WebKit's loss. The three are inlined
  wherever they are called, also outside the search, so the engine file grows from 866,012 to
  1,059,475 bytes (188,587 to 207,240 compressed; the constructor alone adds 33 KB,
  `preview_move` 75, and `unmake_move` 85), and the package to 2,932,309 bytes packed. Against
  0.8.0, one thread now searches 1.10 and 1.11 times the positions in Chromium and in WebKit,
  1.25 and 1.26 in Firefox (1.06 and 1.06 with its baseline compiler), and 1.15 and 1.16 in
  Node (13 searches, after `d4 c3` and the second position).
- Not kept:
  - The evaluation's ranks in locals. Of the module's stack, the evaluation sets up 48 bytes at
    every call for the four largest gains of each player (`RankedGains`) of a net without a
    layer, and 208 more with the layer, for the ranks again and the closure value with the 19
    gain summaries. The ranks are in memory because a loop sets the ranks that no candidate takes
    through a variable index; started at one, with the fourth cleared when three squares are
    empty, they are locals, and only the summaries' 160 bytes remain. The native build then runs
    0.75% fewer instructions, but one thread gains under 1% in three runs of 13 searches against
    the package before it: Chromium +1.6, +1.4, and +0.4% (second position +0.6, +0.7, +0.8),
    WebKit +0.3, +0.6, +0.2 (+0.3, +0.9, +0.6), Node +0.8, +1.0, +1.4 (+0.9, -0.1, +0.9), and
    Firefox -0.7 and +0.3 (-0.2, +0.4; one run failed). It is
    `build/threads/native-gap/evaluation-ranks-in-locals.patch`.
  - The gain summaries in locals. They are passed by reference to `gain_layer_residual`, in
    another file, which link-time optimization does not inline (Binaryen inlines it afterwards,
    once LLVM has put them in memory). `[[gnu::always_inline]]` on it leaves the engine file the
    same byte for byte and costs the native build 0.5% more instructions. The layer's 16 input
    pairs (64 bytes) stay in memory by design: the loop over them is kept rolled, and each is
    read with one load and splat. The ranking's vectors are all locals.
  - Canonical keys compared without a branch (`lhs.low < rhs.low + (lhs.high < rhs.high)`, about
    half of V8's instructions for the two comparisons): Node +0.5 and +1.7% (7 searches), but
    the native build runs 0.7% more instructions (`key-comparison-borrow.patch`).
  - The search's lambda that searches one move inlined into `negamax` too: Node +1.4 and +1.4%
    and the native build 1.5% fewer instructions, but Chromium -0.5 and -0.8%, WebKit +0.6 and
    -0.2%, and Firefox -0.3 and +1.3% (13 searches), for a file 108 KB larger
    (`search-move-inlined.patch`).
  - The move picker's 49 moves left unset instead of cleared at every node: Node -0.6 and +0.5%
    (7 searches), and the native build 0.06% fewer instructions.
- What else passes through memory at every position, natively too: the search's result,
  `std::optional<NodeResult>`, 20 bytes, more than the 16 that x86-64 returns in registers; the
  child's view, 32 bytes passed by value to `negamax`; and the `MoveUndo` that
  `make_move_unchecked` fills. The 144 bytes `negamax` copies are both players' 36 line patterns
  (`LinePatterns`), and the 98 `advance` copies are both players' gains on the 49 squares. A
  node that is expanded reads all of both; at a leaf the evaluation reads only the side to move's
  patterns, so about nine of the eighteen vector instructions of that copy move nothing used.

## 2026-12-07: what does one engine file with threads cost the browser package?

Nothing on one thread, once it is built with link-time optimization: the package's one engine
file, which has WebAssembly's threads, searches on one thread 1.01 to 1.05 times the positions a
second of 0.8.0 in Chromium 151, Firefox 153, WebKit 26.5, and Node 24. Without link-time
optimization the same kind of file searched 0.95 to 0.99 times (the entry below on threads in the
browser package). The browser preset had link-time optimization off since the package was added
(0a535e4); the native release build has always had it on. Analyses are unchanged: on a new engine, or after `reset()`, the 60
fixed-depth requests of the comparison with 0.8.0 and its 6 errors return what 0.8.0 returns,
with their 188 progress reports, in Node with either board or both, and the three requests of
the browser check do in each browser.

One thread, positions a second against 0.8.0, median of seven searches of 1,000 ms, each on a
new engine, the builds interleaved; the browsers in a new Worker of an isolated page each time,
Node 24.18 in one process:

| Build | Position | Chromium | Firefox | WebKit | Node |
|---|---|---:|---:|---:|---:|
| thin link-time optimization, the package's | after `d4 c3` | 1.032 | 1.050 | 1.023 | 1.047 |
| | 10 stones | 1.038 | 1.055 | 1.030 | 1.055 |
| full link-time optimization | after `d4 c3` | 1.044 | 1.055 | 1.022 | 1.069 |
| | 10 stones | 1.032 | 1.046 | 1.022 | 1.062 |
| thin, and `-msimd128` on every file | after `d4 c3` | 1.039 | 1.065 | 1.032 | 1.048 |
| | 10 stones | 1.034 | 1.048 | 1.029 | 1.048 |

- Thin is what CMake's `INTERPROCEDURAL_OPTIMIZATION` gives with Emscripten (`-flto=thin`).
  Full against thin: +1.2 and -0.6% in Chromium, +0.5 and -0.9% in Firefox, -0.1 and -0.8% in
  WebKit, +2.1 and +0.7% in Node, within the spread of the rounds (about 1%) except in Node.
  Not a gain everywhere, so not kept.
- `-msimd128` on every file, which lets the compiler vectorize any loop and would not raise
  the browsers the file needs, since it has vector instructions already: +0.7 and -0.4%, +1.5
  and -0.7%, +0.9 and -0.1%, 0 and -0.7%. Nothing.
- With two options in a row giving nothing measurable, the search for more stopped there:
  the optimization levels of the link and of `wasm-opt` (both `-O3`) and `wasm-opt`'s other
  passes were not tried. Natively one thread searches about 6.9M positions a second with its
  default table of 64 MiB and 7.4M with the package's 16 MiB; the browsers search about 5.0M
  (Firefox's baseline compiler 0.8M).
- 2, 4, and 8 threads search more positions a second than with the separate threaded file
  (1.88, 3.55, and 6.42 times 0.8.0's one thread in Chromium, against 1.80, 3.40, and 6.11).
  Against its own one thread, which is faster now, they reach a depth about as much sooner as
  before (the entry below on threads). Against the separate files, with both packages in one
  run, each of the 30 positions searched by each in turn for 2,000 ms: at 1, 2, 4, and 8 threads
  the one file reached one thread's deepest depth 1.05, 1.04, 1.06, and 1.03 times as fast in
  Chromium, 1.06, 1.01, 1.09, and 1.06 in Firefox, and 1.03, 1.09, 1.05, and 1.01 in WebKit;
  the exact result 1.06, 0.91, 1.03, and 1.11 times as fast in Chromium and 1.05, 1.12, 1.14,
  and 1.08 in WebKit (10 positions; Firefox reached it in 2). Two runs of one package differ by
  as much as the one slower figure: 1.63 and 1.44 for 2 threads to the exact result in
  Chromium.

The memory is now made by the package, at the size an engine's options need:

- A browser sets aside the largest size of a shared memory when the memory is made, so the
  module cannot declare 2 GiB for every engine as the separate files did. Emscripten 6.0.6
  grows a memory by at least 5% of its size (it tries 20%, 10%, and 5%, each at most 96 MiB more
  than asked) and caps that at the 2 GiB the module declares, not at the given memory's own
  largest size, so a memory whose largest size was the need could not grow, and with 16
  threads, a 1024 MiB table, and both boards the module stopped. The memory now starts at its
  largest size and never grows. Only the pages the engine writes take memory from the system.
- What the engines need, the smallest memory with which `createEngine` and the heaviest requests
  succeed in Node (bisected to 1 MiB, Node 24): five lines from the empty board for 10 s, five
  lines from a position of 30 stones to the end of the game (17 plies, 39 s on one thread), a
  10 s search after `d4 c3`, and 30 timed analyses in a row along one game, on one thread or 16
  as the options say; with the 5x5 board first 25 lines of a position of 8 stones after seven
  other positions. Against what the package gives (16 MiB besides the tables, 32 MiB more with
  the 5x5 board, and 2 MiB for each thread after the first):

  | Options | Need (MiB) | Given (MiB) |
  |---|---:|---:|
  | default | 19 | 32 |
  | a net given as `net` | 20 | 32 |
  | 16 threads | 35 | 62 |
  | 1024 MiB table | 1,027 | 1,040 |
  | 1024 MiB table, 16 threads | 1,043 | 1,070 |
  | 5x5 board alone | 58 | 80 |
  | both boards | 74 | 96 |
  | both boards, 16 threads | 80 | 126 |
  | all of these, with or without a net | 1,088 | 1,134 |

  Short searches needed the same (19, 35, 1,027, 1,043, 58, 74, 80, 1,088), so what a search
  needs does not grow with its length, its lines, or the analyses before it: the need is the
  tables, about 3 MiB for the rest, and on threads about 1 MiB for each helper's stack, taken
  when a search starts its helpers. A smoke-test case runs five lines to the end of the game on
  an engine of the default options.
- Running out during `analyze`, with a memory forced below the need: on one thread `createEngine`
  already refuses (`out_of_memory`, as it checks room for the tables and 1 MiB more), but on 2
  and 16 threads it succeeds and the search fails as it starts its helpers. With 16 threads in
  20 MiB, `analyze` threw `RuntimeError: Aborted()`; in 30 to 34 MiB, and with 2 threads in
  19 MiB, it threw embind's `BindingError: parameter 0 has unknown type`, because Emscripten's
  `pthread_create` does not check the allocation of a thread's stack (`memset` on what
  `malloc` returned) and the thread was laid out from address 0, over the engine's data; a build
  with assertions stops there instead (`Aborted(Assertion failed ...)`). Every later `analyze`
  of that engine threw, `reset()` and `dispose()` returned, and a new engine analyzed normally.
- A request the browser cannot meet rejects with `out_of_memory` before anything is downloaded.
  Tested with a `WebAssembly.Memory` that refuses more than 200 MiB, and in Node limited to
  512 MiB a module. A phone was not tested.

The package is 2,909,600 bytes packed, up from 2,863,878 in 0.8.0 and down from 3,057,785 with
the separate threaded file. Its `.wasm` is 807,528 bytes (184,730 compressed), against 577,288 in
0.8.0, and its script 62,747 against 47,775.

How `index.mjs` loads the script. It first imported `poe2-engine.mjs` with `import()` by its URL,
so that the threads' Workers could load the same file again. That broke a path 0.8.0 loaded on:
a classic Worker cannot run `import()` in Firefox 89 to 113, and Vite's default worker format
(`iife`) makes the site's Worker classic. A site built as for 0.8.0 (Vite 8.4, default worker
format, a classic Worker, no headers) got `engine_unavailable` in Firefox 89 ("Dynamic module
import is disabled or not supported in this context"), while 0.8.0 analyzed there. So
`index.mjs` imports the script statically again, and only the threads' Workers load it by its
URL (`scriptUrl`). That alone did not build: Emscripten 6.0.6 ends a script built with
`EXPORT_ES6`, threads, and Node with a top-level await, `if (isNode) isPthread = (await
import("node:worker_threads")).workerData === "em-pthread"`, and Vite refused it in a classic
Worker ("Module format "iife" does not support top-level await"). The build now makes it the same
test after a promise (`wasm/thread_start.cmake`); in a browser the Worker's name still decides at
once. The `.wasm` is byte for byte the same. With that, the 0.8.0 site built and, with the
package's URLs and with `?url` imports, returned 0.8.0's 206,645 positions at depth 6 after
`d4 c3` and the 5x5 result in Firefox 89.0 (and 89.0b6), Chromium 93.0.4530 (Playwright 1.12's
image), WebKit 16.4, Chromium 151, Firefox 153, and WebKit 26.5; in the current three it requested no engine file
but the `.wasm`. The script bundled into the site's Worker starts nothing by itself: it starts an
engine only in a Worker named `em-pthread`. Vite also bundles the script's own `new Worker(new
URL("poe2-engine.mjs", import.meta.url))` as a Worker file of 32 KB that is never started, since
`createEngine` gives the threads the script's URL; with threads, the requests showed the threads
loading the copied `poe2-engine-<hash>.mjs`. In Firefox 89 the 5x5 engine of 0.8.0 and of this
package each once did not answer within 300 s while the machine was loaded, and answered in 8 s
when run again.

Vite's servers and WebKit: with the static import, WebKit refused the threads of the second
engine with threads behind Vite's development server too, not only behind its preview server
(`threads_failed`, twice in a row; the `import()` package passed there). Both servers send
`304 Not Modified` without the headers of `server.headers` and `preview.headers` (a 200 for
`poe2-engine.mjs` had `Cross-Origin-Embedder-Policy`, its 304 none), and the static import only
changes which of WebKit's loads revalidates. Setting the headers in a middleware before Vite's
own, which then stay on the 304, made the development server and a production build pass in
Chromium 151, Firefox 153, and WebKit 26.5, so `docs/wasm.md` shows that configuration.

Browsers at the floor, Chrome 91, Firefox 89, and Safari 16.4: Chromium 92.0.4498 (in Playwright
1.11's image), Firefox 89.0 (1.12's), and WebKit 16.4 (1.33's) each made a shared memory of 1,
640, and 32,768 pages on a page without the isolation headers, also where `SharedArrayBuffer`
was hidden (Firefox, WebKit). In each, the engine on one thread returned 0.8.0's result after
`d4 c3` at depth 6 (`d3`, 5, 176,128 positions), the same after `reset()`, and the error after
`dispose()`; asked for 4 threads it searched on one. Chromium 92 with the headers searched on 4
threads. Playwright's Firefox 89 was not isolated with the headers and its WebKit 16.4 had no
`SharedArrayBuffer` even with them, so threads were not tried there. Android and iOS were not
tested. Where a browser cannot make a shared memory, `createEngine` rejects with
`unsupported_browser` before it downloads anything.

Chrome 91 is not the floor everywhere, though: on Android it needs 92 for a page without the
headers. That is from Chromium's source, read for the review of this work, not from a test. At
91.0.4472.77 WebAssembly's threads are on only with the `WebAssemblyThreads` feature, with
`SharedArrayBuffer` enabled (on the desktop only, by `SharedArrayBufferOnDesktop`), or in a
cross-origin isolated page, so Chrome 91 on Android ignores `shared` on a page without the
headers and the engine rejects with `unsupported_browser`; with the headers it runs. At
92.0.4515.107 `SharedArrayBuffer` is enabled unconditionally and only its constructor is hidden
from a page that is not isolated, and the `WebAssemblyThreads` feature is gone at 94. Chromium
92.0.4498 is a build from before that hiding: `SharedArrayBuffer` was still defined on its plain
page, so it did not show the case of a hidden constructor. Chromium 94.0.4595.0 (the browser of
Playwright 1.14's image) does: on a page without the headers `SharedArrayBuffer` was undefined,
it made the shared memories of 1, 640, and 32,768 pages, and the engine on one thread returned
0.8.0's result, the same after `reset()`, and the error after `dispose()`.

What cost one thread 2 to 3% in Chromium when the search learned threads (the entry below on
threads in the browser package) is one call that V8 stopped inlining. Files built without
link-time optimization at 44e647c and a78bc32, as at the time:

- It reproduces in Chromium 151 and not in Firefox 153 today: against 0.8.0, 0.994 and 0.984 at
  44e647c and 0.974 and 0.974 at a78bc32 in Chromium, 0.992 and 0.996 against 1.007 and 0.998 in
  Firefox (seven rounds, interleaved). WebKit and Node never showed it.
- A profile of Chromium (its DevTools sampling profiler on the page's own thread, six searches
  of 3 s each, the files built again with function names, which leaves their code the same)
  differs in one place. At a78bc32 `Position::score_gain_unchecked`, in the game library, is a
  function of its own with 7.3% of the samples, and `EvaluationInputs::advance`, in the engine
  library and its only hot caller, falls from 14.7% to 9.1%: the two take 16.4% where advance
  took 14.7%, most of the 2.5% fewer positions a second (4.39M against 4.50M under the profiler).
  V8's trace (`--js-flags=--trace-wasm-inlining`) shows advance compiled by the optimizing
  compiler with the call inlined at 44e647c ("decided to inline") and never at a78bc32, where its
  call was looked at only as negamax considered inlining advance itself, which both files decline
  for lack of budget. The two functions are the same instructions in both files apart from the
  numbers of the functions they call.
- With V8's inlining off (`--js-flags=--no-wasm-inlining`), the two files search equally fast,
  4.30M and 4.35M, with the call a function of its own in both. With synchronous tier-up
  (`--wasm-sync-tier-up`) a78bc32 still does not inline it, so it is not a race between
  compiler threads. Why V8 compiles advance differently in two files whose functions are the
  same was not found.
- Ruled out, where the data is: the stack started 32 bytes past a 64-byte line at 44e647c and on
  one at a78bc32 (static data grew by 16 KiB). Started 16, 32, and 48 bytes lower, neither file
  changed by more than 1% in Chromium or Firefox.
- Link-time optimization inlines the call at build time: `score_gain_unchecked` is not a
  function of its own in the package's file, so V8's choice no longer reaches it. Under the same profiler that
  file searches 4.68M positions a second, 1.03 times 44e647c's.

## 2026-12-07: what does it cost to reuse an engine for unrelated positions?

Nothing now. A search whose root reaches nothing that earlier searches left searches exactly as
on a new engine: the same positions and the same result. Before, ten unrelated late positions in
a row on one engine took 1.95 times the positions of a new engine for each at 64 MiB, and 4.94
times with two lines at 16 MiB, as in the browser package, through two faults in how the table
replaced its entries and, for about a tenth of it, the history scores the engine carried over.
The table now knows which search stored each entry ([api.md](api.md#transposition-table)). The
same rules make the positions of one game, searched one after another, cheaper than on new
engines, though not the same as on them.

The two faults, and the history scores:

- Old entries crowded out new ones. The table kept the deeper of two entries and knew nothing of
  age, so the deep entries that earlier searches left refused the mostly shallow entries of a new
  search. Over the ten unrelated positions at 64 MiB, the share of a search's stores the table
  refused rose from 13% in the second search to 97% in the tenth, where a new engine refuses 1
  to 8%, and 99.9% of the table was out of the tenth root's reach. At 16 MiB it reached 99.8%.
- A deeper reduced score refused a full search's score at the same key, though the full search
  may not use the reduced one. A depth-7 search between timed searches of the same position, as
  a site does that shows a quick depth before a timed analysis, had 80 to 94% of its stores
  refused for this reason on four threads, so the threads shared nothing, and it took 240 to 320
  ms where a new engine takes about 43.
- The history scores, halved and not cleared for an unrelated root, cost another 8 to 10%.

What the engine does now:

- Each entry records the search that wrote it, in a byte that was padding. An entry an earlier
  search left for a position the root cannot reach (no orientation of the root's stones fits in
  its stones, colour by colour) counts as an empty slot, and each bucket chooses its victims
  afresh in each search. That gives the identity above. Searches are numbered 1 to 255, and the
  tests check the identity after more searches than that.
- When the root does not continue the previous root, that is, does not hold its stones, the
  earlier entries it does reach are replaced before the depth rule applies, and the history
  scores are cleared. Otherwise both carry over as before.
- At one key a full search's score replaces a reduced one whatever their depths. Within one
  search that decides nothing, so a new engine, and one after `newgame`, searches as before.

Measured by positions searched on one thread, against a new engine for each position, along five
games of the engine's self-play: exact searches from 30 stones on, and node budgets of 700,000
and 7 million positions, searched the way timed searches are, standing for 100 ms and 1 s.
Exact cells give the positions of the whole sequence against new engines and the largest ratio
for one position of at least 100,000; budget cells give the mean change in completed depth and
the share of positions a depth shallower. Each rule tried clears the history scores off the
line:

| Sequence (table, lines) | Before | Clear the table off the line | Age first | Reach only | Age first always | Now |
|---|---|---|---|---|---|---|
| exact, five games in a row (16 MiB, 1) | 4.77 / 13.7 | 0.80 / 2.9 | 0.72 / 1.2 | 0.72 / 1.1 | 0.73 / 1.2 | 0.72 / 1.1 |
| exact, one game forward (16 MiB, 2) | 2.02 / 4.1 | 2.02 / 4.1 | 1.02 / 1.7 | 0.80 / 1.9 | 0.98 / 1.6 | 0.80 / 1.9 |
| exact, one game backward (16 MiB, 2) | 1.09 / 1.6 | 1.00 / 1.0 | 0.91 / 1.3 | 1.03 / 1.8 | 0.94 / 1.2 | 0.94 / 1.2 |
| 1 s, one game forward (16 MiB, 1) | −0.14 / 17% | −0.14 / 17% | −0.12 / 13% | +0.25 / 2% | −0.06 / 9% | +0.25 / 2% |
| 1 s, one game backward (16 MiB, 2) | −0.76 / 62% | 0.00 / 0% | −0.02 / 6% | −0.75 / 63% | −0.04 / 7% | −0.04 / 7% |
| 1 s, five games in a row (16 MiB, 2) | −0.95 / 60% | −0.47 / 38% | −0.14 / 16% | −0.04 / 9% | −0.13 / 15% | −0.06 / 10% |

- Clearing the table when the root does not continue the previous one gives the identity, but
  nothing within a game, where the table fills with dead entries too: from the second move of a
  game at 1 s and 64 MiB, 73 to 97% of the table was out of the root's reach and 77 to 86% of
  the stores were refused. It also gives up what a backward sequence gains.
- Age first, every earlier entry replaced before the depth rule, gives up the gains of a forward
  sequence, whose earlier entries are mostly still of use.
- Reach only, the entries the root cannot reach replaced first, fails backward: every entry of
  a later position is reachable from an earlier one, and the deep ones refuse the new search.
- Age first always, with reach as now, loses the forward gains of age first. Age first only off
  the line, which is what the engine does now, is never far from the best rule in any row.
- At 100 ms no rule loses more than 0.02 of a depth against new engines, and most gain up to
  half a depth. Before, several games in a row on one engine lost 0.45 of a depth, with 43% of
  the positions a depth shallower (16 MiB, two lines).
- The depth-7 search between timed searches now takes 22 to 42 ms on four threads, less than on
  a new engine, because the timed search before it left what it needs. The timed searches in
  between reach depth 12, where a new engine reaches 11 and before they climbed to 14, because
  the depth-limited search could replace nothing of theirs.
- A new engine pays nothing for the table's bookkeeping. Over 25 rounds of 1 s searches from two
  positions, one thread searched 1.001 and 1.000 times the positions a second of the engine
  before the change. A depth-10 search of the position after `d4 c3`, 61.1 million positions in
  both engines, runs 0.02% fewer instructions and as many cycles (45.53 billion against 45.60,
  the means of five interleaved runs). The first version of the change ran 0.47% more
  instructions and 0.65% more cycles there, with 0.8% more operations dispatched and the same
  branch misses. Its store worked out a slot and three flags and recorded in the bucket the
  search that wrote it; it now works out only the slot, returned as a number with one value for
  none, and a bucket's entries say whether the current search wrote it. Counts by function do not
  say which part of the 0.47% each change removed, because each build inlines differently: one
  `nop` in the store of the engine before the change adds 0.1% of instructions, 7.5 times what
  the `nop` itself executes. On four threads it searches 0.99 times the positions a second of the
  engine before the change (15 rounds of 1 s, two positions; the first version 0.985). Four
  threads search ten late positions to their end in the same time (1.00, median of three
  rounds), and three openings to depth 11 in 1.09 times the time, a median of six rounds that
  ranged from 0.96 to 1.18, where the engine before the change itself took 51 to 62 s.
- In games against the engine before the change, one thread each, 64 MiB, on the balanced
  holdout book, it scored 49.95% at 100 ms a move (2,000 games, 999 to 1001, 95% interval 48.0
  to 51.9) and 52.0% at 1 s a move (600 games, 312 to 288, 48.8 to 55.4). Both are rows of kind
  `comparison` in `eval/results.csv`. That is what the sequences above predict for one game on
  one engine at 64 MiB: nothing at 100 ms, and at 1 s about a tenth of a depth in the middle of
  the game.

What cannot be had:

- The same search as on a new engine for a related position. The entries an earlier search left
  change the order of moves and the windows, so positions scatter around a new engine's: in
  exact searches forward the median is 0.32 times a new engine's positions and 2% are above 1.25
  (one at 2.62), backward the median is 0.66 and the largest 1.23, and in jumps along a game
  0.58 and 1.62. Removing the scatter means giving up the reuse, which forward is worth 3 to 50
  times on the positions that gain most.
- The 2.62 is the second of two lines one move after a position searched to its end (64 MiB),
  and 0.8.0 needs 2.90 times there. With one line the reused engine needs 0.83 times. The extra
  positions are in the reduced depths, which meet the exact scores of the search before deep in
  their tree: 12.1 million positions up to depth 16 against a new engine's 2.8 million, while
  the full search needs 1.4 million against 2.4. It is not the entries the table keeps (age
  first gives 2.24, age first always 2.19) nor the history scores, and the reduced depths do
  better with those scores than without: taking none of an earlier search's scores in them
  gives 6.65 times.
- The same on threads: threads that search together count different positions from run to run
  anyway.

How it was found: a browser check gave one thread 120 s for each of ten late positions on one
reused engine, and the Firefox of the test image, which runs WebAssembly at a sixth of the other
browsers' speed, needed 90 s for the last one in one run and more than the 120 s in another.

## 2026-12-07: can the browser package search on threads?

Yes, in its one engine file, and about as well as natively: in Chromium 151, Firefox 153, and
WebKit 26.5, 4 threads reach a depth of a timed search 1.8 to 2.2 times as fast as one and an
exact result 2.5 to 2.9 times as fast, where the native engine gets 2.2 and 2.9. One thread
searches 1.01 to 1.05 times the positions a second of 0.8.0 in the same file
([wasm.md](wasm.md#threads)); what the one file costs and gains is in the entry above on it.

How it works: the engine file is the sources compiled with `-pthread` (Emscripten 6.0.6). The
search starts its helper threads for each search and joins them before it returns, as natively,
and nothing in the search was changed for the browser. Emscripten runs each thread in a Worker
from a pool that `createEngine` fills before it resolves, one Worker for each thread after the
first (`PTHREAD_POOL_SIZE` is read from the module's options, so each engine gets its own number,
and an engine with one thread starts no Worker). A joined thread gives its Worker back to the
pool at once, on the calling thread, so a search can start and join its helpers any number of
times without returning to the event loop: 30 analyses in a row in a Worker passed in each
browser and in Node. A pool of helpers kept waiting between searches would have needed the
native search to change, and was not needed. Where the pool is empty, Emscripten by default
makes a Worker on demand, and its documentation warns that such a Worker starts only after the
calling thread returns to its event loop, which a search waiting for it never does. The file is
linked with `PTHREAD_POOL_SIZE_STRICT=2` instead, which makes such a thread fail to start; the
engine is built without exceptions, so that stops the module (`Aborted()`, tested with a pool
too small for the search). The only way to ask for more threads than the pool holds is a second
analysis started from `onProgress` of the first, so an engine with threads refuses it with
`invalid_request`; Node ignores the setting and makes the Worker.

Measured in a Worker of an isolated page in the browsers of Playwright 1.62's image, on the
development machine (Ryzen 7 7700, 8 cores, 16 logical processors; WebKit reports 8). Each
search ran on a new engine in a new Worker. Positions a second, median of seven searches of
1,000 ms, against 0.8.0:

| Engine | Position | Chromium | Firefox | WebKit |
|---|---|---:|---:|---:|
| 0.8.0 | after `d4 c3` | 4.86M | 0.76M | 4.88M |
| one thread | after `d4 c3` | 5.03M (1.03) | 0.80M (1.05) | 4.92M (1.01) |
| 2 threads | after `d4 c3` | 9.16M (1.88) | 1.44M (1.89) | 8.36M (1.71) |
| 4 threads | after `d4 c3` | 17.27M (3.55) | 2.76M (3.63) | 15.87M (3.25) |
| 8 threads | after `d4 c3` | 31.22M (6.42) | 4.79M (6.28) | 28.61M (5.86) |
| 16 threads | after `d4 c3` | 38.45M (7.90) | 5.47M (7.18) | |
| 0.8.0 | 10 stones | 4.83M | 0.71M | 4.88M |
| one thread | 10 stones | 4.99M (1.03) | 0.75M (1.05) | 5.04M (1.03) |
| 2 threads | 10 stones | 9.06M (1.88) | 1.38M (1.94) | 8.34M (1.71) |
| 4 threads | 10 stones | 17.37M (3.60) | 2.73M (3.83) | 16.06M (3.29) |
| 8 threads | 10 stones | 31.68M (6.56) | 4.85M (6.80) | 28.74M (5.89) |
| 16 threads | 10 stones | 38.58M (7.99) | 5.58M (7.84) | |

Time to a depth, as in the entry of 2026-12-06 below: the 30 positions of that entry, one
timed search of 2,000 ms each, the geometric mean of one thread's time to its deepest depth over
the threads' time to it, and the same for the exact result over the positions where one thread
reached it (10, and 2 in Firefox, where it is slower):

| Threads 2 / 4 / 8 | Deepest depth | Exact result |
|---|---|---|
| Chromium | 1.36 / 2.07 / 2.61 | 1.63 / 2.88 / 4.17 |
| Firefox | 1.43 / 2.18 / 2.93 | 1.61 / 2.66 / 4.16 |
| WebKit | 1.32 / 1.79 / 2.38 | 1.44 / 2.47 / 3.64 |

- The Firefox of the image runs WebAssembly with its baseline compiler only, at a sixth of the
  others' speed, also when started without Playwright; turning the optimizing compiler on alone
  stopped the module from loading. Its ratios are of that compiler.
- Until the next entry the threads were a second engine file, loaded only for an engine with
  more than one thread, beside the one-thread file of 0.8.0. On one thread that threaded file
  searched 0.95 to 0.99 of 0.8.0's positions a second, and the one-thread file 0.97 to 1.01;
  2, 4, and 8 threads reached a depth 1.34 to 1.49, 1.84 to 2.23, and 2.35 to 3.07 times as fast
  as one, and an exact result 1.49 to 1.75, 2.49 to 2.73, and 3.31 to 4.82 times.
- An engine reused along a game keeps the speedup of timed searches: 4 threads reached the
  deepest depth of 15 positions of one game, 500 ms each, 1.95 times as fast on one engine and
  2.01 on a new engine for each (Node 24). A search stopped by `maxDepth` after deeper searches
  on the same engine is slower on threads than on one, as natively: after `d4 c3`, depth 7
  alternating with 150 ms searches took 226 to 407 ms on 4 threads and 73 to 285 ms on one
  (75 and 294 ms on a new engine), with the threads' node counts growing from search to search.
- Stacks: Emscripten gives each thread `DEFAULT_PTHREAD_STACK_SIZE`, which defaults to the
  main stack's 1 MiB. Relinked with stack checks and run on 8 threads through deep searches
  (late positions to their exact result, the deepest at ply 47), 16 KiB passed and 8 KiB
  overflowed in an opening search: about 0.65 KiB a ply, so 49 plies need about 32 KiB. An
  overflow without the checks overwrites memory silently, so the file keeps 1 MiB.
- Headers, in all three browsers unless named: with `Cross-Origin-Opener-Policy: same-origin`
  and `Cross-Origin-Embedder-Policy: require-corp` on every response, threads work; without
  them `threadSupport()` gives `not_cross_origin_isolated` and the engine searches on one thread
  as before; with them on the page alone the browsers refuse to start the page's own Worker;
  with the engine's script alone lacking them, the threads' Workers are refused, which left
  `createEngine` waiting forever until it watched for that error (now `threads_failed`, and the
  same Worker can then create an engine with one thread); with `credentialless` Chromium and
  Firefox isolate the page and WebKit does not. WebKit also refuses the Workers when its cached
  script is revalidated by a 304 without the headers, which is what Vite's preview server sends.
  Both failures were checked again with the one file and end in `threads_failed`.
- An engine with threads also works on the page's own thread, where Emscripten waits by
  spinning, and with Vite 8.4's development server and production build in Chromium, Firefox,
  and WebKit, with the package's own URLs or `?url` imports; behind the preview server WebKit refused
  the threads of the second engine with threads, for the 304 above.
- `createEngine` takes 10 to 28 ms in Chromium with 1 to 16 threads, 26 to 39 in Firefox, and
  16 to 32 in WebKit with 1 to 8, the files cached.

## 2026-12-06: do threads speed up an analysis of several lines as much as of one?

To a depth, yes; to the exact result, a little less. The root of a multi-line analysis shares out
no moves (`search_root_groups` neither marks its moves nor puts them off), but every node below
it does, and that is enough. Nothing was changed.

Measured as in the next entry, on its 30 positions and machine, with `analyze` asked for 1, 3,
or 5 lines; each speedup is against one thread asked for the same number of lines. Threads 2 /
4 / 8:

| Lines | 100 ms | 2 s | Exact result |
|---:|---|---|---|
| 1 | 1.51 / 2.23 / 3.12 | 1.45 / 2.37 / 3.23 | 1.71 / 2.89 / 4.76 |
| 3 | 1.50 / 2.31 / 3.19 | 1.56 / 2.53 / 3.77 | 1.58 / 2.74 / 4.17 |
| 5 | 1.53 / 2.31 / 3.19 | 1.59 / 2.45 / 3.55 | 1.61 / 2.62 / 3.99 |

- To a depth, 3 and 5 lines gain as much as one line or more; the differences are within the
  spread of repeated runs (0.2 at 2 s with 2 threads).
- To the exact result, 3 and 5 lines gain 0.84 to 0.95 of what one line gains. Sharing out the
  root's moves might recover that; on the measured positions it would save at most about a sixth
  of the time to the exact result on 8 threads.

## 2026-12-06: what makes threads that search together reach a depth sooner?

A thread that puts off a move whose position another thread is searching (a simplified ABDADA)
makes 2, 4, and 8 threads reach a depth of a timed search about 1.5, 2.2, and 3.2 times as fast
as one, where sharing the table alone gave 1.1 to 1.3, 1.3 to 1.6, and 1.6 to 2.0. Four threads
against one at 100 ms a move then score 55.0% instead of 50.5% on the holdout book, which is
close to what one thread gets from twice the time (55.6%), and 53.5% at 1 s a move. Nothing else
tried came close, and nothing added to it.

The 0.8.0 search with the threads of 986dbea shared only the table: four threads searched 3.9
times as many positions a second as one and won nothing in games (50.5%, +5 normalized Elo, at
100 ms on the holdout book). Each variant was timed in a scratch harness on 30 positions from
`eval/openings/development-v2.txt`: 10 book lines as they are (2 to 14 stones), 10 played on to
22 stones and 10 to 31 stones by one thread at 20,000 nodes a move. Every position got a fresh
engine and one timed analysis, which recorded when each depth was reported. For each position
the target is the deepest depth one thread reported, and the speedup is one thread's time to it
over the threaded time to it (a search that never reached it is credited with its whole time).
The tables give the geometric mean over positions; at 100 ms the 30 positions ran four times
(120 searches). One thread solves the 10 late positions in 0.16 to 0.41 s, which gives the last
column. Release build, Ryzen 7 7700 (8 cores, 16 threads), unpinned, machine otherwise idle.

| Threads 2 / 4 / 8 | 100 ms | 2 s | Exact result |
|---|---|---|---|
| Table only (986dbea) | 1.06 / 1.29 / 1.55 | 1.31 / 1.55 / 1.95 | 1.18 / 1.34 / 1.67 |
| Helpers start after the first depth | 1.06 / 1.27 / 1.56 | 1.30 / 1.63 / 1.97 | 1.15 / 1.31 / 1.65 |
| Helpers skip depths (the skip-size and skip-phase tables of chess engines) | 1.42 / 1.98 / 2.62 | 1.49 / 2.34 / 3.05 | 1.32 / 1.59 / 2.21 |
| Odd helpers one depth ahead of the calling thread | 1.14 / 1.37 / 1.74 | 1.35 / 1.77 / 2.27 | 1.14 / 1.34 / 1.82 |
| A helper starts its root at a different move | 1.19 / 1.50 / 1.78 | 1.17 / 1.45 / 1.70 | 1.17 / 1.49 / 1.83 |
| Noise of ±2,000 in a helper's history | 1.29 / 1.69 / 2.12 | 1.35 / 1.76 / 2.17 | 1.03 / 1.27 / 1.60 |
| Put off moves being searched, from depth 2 | 1.48 / 2.16 / 3.12 | 1.57 / 2.25 / 3.37 | 1.76 / 3.00 / 4.95 |
| The same from depth 3 | 1.58 / 2.24 / 3.21 | 1.61 / 2.35 / 3.37 | 1.73 / 2.99 / 4.94 |
| The same from depth 4 | 1.53 / 2.24 / 3.06 | 1.61 / 2.38 / 3.44 | 1.77 / 2.93 / 5.10 |
| The same from depth 5 | 1.57 / 2.24 / 3.15 | | |
| From depth 3, with skipped depths | 1.40 / 2.08 / 2.98 | 1.62 / 2.35 / 3.22 | 1.84 / 3.13 / 5.06 |
| Committed: from depth 3, helpers after the first depth | 1.51 / 2.23 / 3.12 | 1.45 / 2.37 / 3.23 | 1.71 / 2.89 / 4.76 |

- The spread is wide: for the committed search at 100 ms the 10th and 90th percentiles are 1.29
  and 1.75 with 2 threads, 1.88 and 2.69 with 4, and 2.59 and 3.77 with 8. Two runs of the
  committed search at 2 s gave 1.45 and 1.68 with 2 threads, so rows that differ by less than
  about 0.2 there are the same. One thread of the committed search measured 1.00 against one
  thread of 986dbea at both times. At fixed node counts and depths it prints what 0.8.0 prints
  but for the fields the threads added (60 openings, four nets), and it searches 1.036 times as
  many positions a second as 0.8.0 (two positions, 1 s, 15 rounds).
- What held the table-only threads back was repeated work, not speed: the threads searched 1.9,
  3.8, and 7.1 times as many positions a second as one, but needed 1.8, 3.0, and 4.7 times as
  many positions to reach the depth at 100 ms. Putting off moves cuts that to 1.25, 1.67, and
  2.26.
- Putting off a move: at a node with at least the minimum depth left, each thread marks the
  position it is about to search in a shared set of 16,384 hashes and removes the mark after.
  Another thread at that node puts off a move whose position is marked, searches the node's
  other moves, and comes back to the moves it put off, whose scores are by then often in the
  table. The first move of a node is never put off. Minimum depths 2 to 5 measured the same; 3
  is kept.
- Skipped depths, the next best, add nothing to putting off moves: lower at 100 ms, the same at
  2 s. A different root move or noise in the history gives each helper a different order, but
  less than half of what putting off moves gives.
- The table's size does not limit the threads: with 512 MiB instead of 64 MiB, one thread is
  1.00 times as fast and 8 threads that put off moves 3.17 times (3.37 with 64 MiB) at 2 s.
- Starting the helpers after the calling thread's first depth changes nothing at 100 ms or 2 s.
  It matters at a few milliseconds: with 16 threads and 1 ms a move, 986dbea finished no depth in
  1 of 100 searches here (2 of 100 at 2 ms in an earlier run), and the committed search finished
  depth 5 or more in all of them. Starting 15 helpers takes about 0.5 ms.
- Games: 600 games, 300 opening pairs of `development-v2.txt`, 100 ms a move, one engine with
  four threads against the same engine with one. The committed search scored 54.8% (95%
  interval 50.6 to 59.4; pairs 49 won, 231 even, 20 lost; +51 normalized Elo, `accept_alt` at
  20). 986dbea on the same games scored 51.7% (47.3 to 56.1; 38 won, 234 even, 28 lost; +18).
- The same match on the holdout book, 2,000 games on the same 1,000 openings for both, each a
  row of `eval/results.csv`: the committed search scored 55.0% (52.5 to 57.6; pairs 169 won,
  762 even, 69 lost; +51 normalized Elo, `accept_alt` at 20) and 986dbea 50.5% (48.0 to 53.0;
  116 won, 778 even, 106 lost; +5).
- At 1 s a move the committed search with four threads scored 53.5% against one thread (49.5 to
  57.7; pairs 40 won, 241 even, 19 lost; +39 normalized Elo, undecided at 20): 600 games on the
  first 300 of those openings, a row of `eval/results.csv` (build 000204-53e78a2dfe71, whose
  search is the committed one). On the same 300 openings the 100 ms match gave four threads
  54.5%, so ten times the time takes little or nothing from the gain. The table-only threads
  were not played at 1 s.
- What more search is worth at 100 ms a move: one thread given twice the time scored 55.6%
  against one thread (52.3 to 59.1, +60) and given four times the time 57.0% (54.0 to 60.4,
  +78), 1,000 games each on the holdout book (`poe2_runner series`, so not in the ledger). Four
  threads therefore play roughly like one thread with twice the time, and the table-only
  threads had turned almost none of their extra positions into strength.
- The exactness check (`poe2_exact_stress 1500 16`) found no failure on 2, 4, or 8 threads, and
  `make tsan-check` reported nothing. Faults put in on purpose, as in the entry below, each in
  its own Release build (40-game checks three times, 1,500-game checks once, on 2 and on 4
  threads):

  | Fault | Tests | 40 games | 1,500 games, 2 / 4 threads |
  |---|---|---:|---:|
  | A node never comes back to the moves it put off | 2 fail | 57 to 101 | 1,621 / 2,483 |
  | A node comes back to all but the last move it put off | 1 fails | 43 to 70 | 1,428 / 1,778 |
  | The helpers start before the calling thread's first depth | 1 fails | 0 | 0 / 0 |

  The first two fail "threads that search together reach the result of perfect play". The third
  cannot make a result wrong, and fails "threads that search together start after the calling
  thread's first depth" in 100 of 100 runs, with the machine idle and with it busy: at the first
  report the helpers had already counted about a thousand positions. That test compares the
  first depth's positions with one thread's instead of asking a 1 ms search on 64 threads for a
  depth: that form failed once in 300 runs of the debug build while the test suite ran beside
  it, and the comparison passed all 300 runs under the same load. Of the three faults of the
  entry below that can make a result wrong, the helper that stores with the calling thread's
  mode was again found only by the 1,500-game checks (17 and 22 failures), and the other two by
  the same tests as before.

## 2026-12-05: what notices a fault in threads that search together?

Four faults put on purpose into the threaded search: fixed tests find two, the exactness check
finds a third, and nothing finds the fourth, which cannot make a result wrong. `make
exact-stress` now plays its 1,500 games on one thread and then on four.

Each fault was built by itself into the Release build of the threaded search. "Tests" are the
engine tests and the table tests; the check (`tests/exact_stress.cpp`) ran with 2 and with 4
threads, two builds at a time, each on two cores and their hyperthreads.

| Fault | Tests | 1,500 games, 2 threads | 1,500 games, 4 threads | 40 games, 2 and 4 threads |
|---|---|---:|---:|---:|
| A helper marks what it stores with the calling thread's mode, not its own | pass | 10 | 7 | 0 |
| A helper ranking lines stores its restricted root | fail | 0 | 0 | 0 |
| A shared probe does not check the bucket's sequence | fail | 0 | 0 | 0 |
| Helpers do not stop when the calling thread's search ends | pass | 0 | 0 | 0 |

- The unchanged build has no failure in any column; each 40-game check ran three times.
- The first fault gives a helper's reduced scores the look of a full search's while the calling
  thread searches its last depth in full, so they can reach a result called exact. It needs a
  helper to lag behind the calling thread and a table left by many searches: on fresh engines,
  at the 16 positions where the check failed, with 4, 16, and 64 threads and 5 to 200 ms, it
  gave 2 wrong lines in 896 analyses. No fixed test was found for it, so it is left to the
  check with threads.
- The second fails "threads that search after a multi-line analysis return the position's own
  result" every time (4 of 4 runs), and the third "threads sharing one bucket never read a mix
  of two entries" (7 of 7, with 276 mixed reads in the first run). The check cannot find the
  third: in a 64 MiB table two threads rarely use one bucket at once.
- The fourth cannot make a result wrong: a helper has the calling thread's clock and depth
  limit, and the calling thread waits for it, so it costs at most the rest of the helper's
  depth. The checks took as long as the unchanged build's.

## 2026-12-05: what notices a search that calls a wrong result exact?

Neither the tests of 0.8.0 nor a check that plays many games noticed all of nine faults put
into the search on purpose: the tests missed two and the check one. Each of the nine now fails
a fixed test, and the check is in the repository as `make exact-stress`.

Each fault is a one-line change, built into the 0.8.0 engine by itself. The check
(`tests/exact_stress.cpp`) plays games on one engine from 16 empty squares, with a time of 1
to 200 ms, 1 to 5 lines, and sometimes a depth limit for every position, and counts a failure
for every result called exact that a full play-out contradicts, that is not from the last
depth, or that is not the last one reported.

| Fault | Tests of 0.8.0 | Failures in 1,500 games | In 40 games |
|---|---|---:|---:|
| A reduced last depth is called exact | fail | 12,532 | 375 |
| Every search reduces late moves, the full search of the last depth too | fail | 1,319 | 53 |
| The full search takes scores from reduced searches | fail | 329 | 0 to 1 |
| Reduced scores are stored unmarked | fail | 358 | 0 to 2 |
| The table answers from an entry one ply too shallow | fail | 16,253 | 484 to 488 |
| The net evaluates a leaf with two empty squares | fail | 31,410 | 937 to 942 |
| The leaf with one empty square is one half-point off | fail | 2,696 | 70 |
| `exact` is decided after the search instead of when a depth finishes | pass | 599 | 11 to 12 |
| A multi-line analysis stores its restricted root in the table | pass | 0 | 0 |

- "Pass" is all 235 tests in the debug and the release build. The unchanged engine has no
  failure in any column; the 40 games were played three times.
- The eighth fault shows only when the clock stops a timed search inside the full search of
  its last depth, and no limit can be chosen to end there. Its fixed test makes the report of
  the last depth take as long as the whole limit. Comparing scores with play-outs alone found
  it 22 times in 1,500 games; requiring the result to be the last report finds it 599 times.
- The ninth needs a second search of one position on the same engine, which a game never
  makes. With it, a search after a three-line analysis returned -1 for a position worth 3 and
  called it exact. Only its fixed test finds it.
- Two faults in what the table may answer are rare enough that 40 games, which the test suite
  plays, usually miss them. Several threads sharing one table would change exactly that code,
  so such a change needs the 1,500 games.

## 2026-12-05: is the 128-bit ranking faster than the 512-bit one in native search?

Yes, on the development machine: with `run2/g000` the release build searches 2.6 to 3.2% more
positions a second when the layer ranks with the 128-bit code and keeps the 512-bit code for
the units' sums. The release build now does that. The 512-bit ranking stays in the source and
in the tests, run by no search (the owner's choice), for a processor on which it measures
faster.

Positions searched in 1,000 ms by three release builds of one source, median of 40 searches in
alternating rounds, on a Ryzen 7 7700:

| Layer code | After `d4 c3` | 10 stones |
|---|---:|---:|
| 512-bit ranking and sums, as in 0.7.0 | 6.52M | 6.60M |
| 128-bit ranking and sums | 6.66M (1.020) | 6.79M (1.028) |
| 128-bit ranking, 512-bit sums | 6.69M (1.026) | 6.81M (1.032) |

- The 10 stones are those of the entry below. With `run1/g002`, which has no layer, the three
  builds are within 0.6% of each other (7.63M and 7.23M, 15 searches), so the chosen build
  searches 0.88 and 0.94 of what a `pattern-gain-v1` net does, where 0.7.0 searched 0.85 and
  0.91.
- All three print the same output at a fixed node count: 60 openings of `holdout-v2` at
  150,000 nodes with each of four nets.
- The repository's build after the change searches 1.025 and 1.034 of the first row
  (20 searches).
- This processor executes a 512-bit instruction as two 256-bit halves, which may be why the
  512-bit ranking loses here: 20.7 ns against 9.0 in the layer benchmark below. No processor
  with full-width 512-bit execution was measured.

## 2026-12-05: how fast is the layer with WebAssembly's vector instructions?

Fast enough that the browser loses about as much to the layer as the native build: with the
layer written for 128-bit vectors, `run2/g000` searches 0.84 to 0.91 of the positions a second
of a `pattern-gain-v1` net, where the portable code searches 0.52 to 0.55. The package's
engine file is now built with that code ([wasm.md](wasm.md#browser-support)). It was first
built as a second file beside one without vector instructions, and the tables below timed
those two: `plain` and `vector` are the same sources built without and with the instructions.
The owner then chose to ship the vector build alone, so a browser without the instructions
gets an error where it used to get the slow engine.

Positions searched in 1,000 ms, median of seven searches, each on a new engine; Node 24, and
Chromium 151 and WebKit 26.5 in a Worker:

| Engine file | Net | Position | Node | Chromium | WebKit |
|---|---|---|---:|---:|---:|
| 0.4.0 | built-in `run1/g002` | after `d4 c3` | 5.40M | 5.51M | 5.88M |
| 0.7.0 | built-in `run2/g000` | after `d4 c3` | 2.85M (0.53) | 3.09M (0.56) | 3.09M (0.53) |
| plain | built-in `run2/g000` | after `d4 c3` | 2.87M (0.53) | 3.05M (0.55) | 3.10M (0.53) |
| vector | built-in `run2/g000` | after `d4 c3` | 4.78M (0.89) | 4.91M (0.89) | 4.94M (0.84) |
| vector | `run1/g002` as `net` | after `d4 c3` | 5.43M (1.01) | 5.56M (1.01) | 5.80M (0.99) |
| 0.4.0 | built-in `run1/g002` | 10 stones | 5.30M | 5.40M | 5.80M |
| 0.7.0 | built-in `run2/g000` | 10 stones | 2.83M (0.53) | 3.01M (0.56) | 3.02M (0.52) |
| plain | built-in `run2/g000` | 10 stones | 2.80M (0.53) | 2.98M (0.55) | 3.03M (0.52) |
| vector | built-in `run2/g000` | 10 stones | 4.74M (0.89) | 4.91M (0.91) | 4.94M (0.85) |
| vector | `run1/g002` as `net` | 10 stones | 5.29M (1.00) | 5.42M (1.00) | 5.65M (0.97) |

The 10 stones are `a1 g7 d4 b6 f2 c3 e5 d2 d6 b4`. One layer evaluation, average over random
inputs (ranking, then the units' sums and output):

| Build | Code | Ranking | Sums and output | Whole |
|---|---|---:|---:|---:|
| WebAssembly in Node | portable | 136 ns | 131 ns | 267 ns |
| WebAssembly in Node | 128-bit | 11.6 ns | 17.9 ns | 29.4 ns |
| native, no flags | portable | 93 ns | 116 ns | 209 ns |
| native, `-msse4.1` | 128-bit | 8.8 ns | 15.2 ns | 24.0 ns |
| native, `-march=native` | 512-bit | 20.7 ns | 10.2 ns | 31.0 ns |
| native, `-march=native` | 128-bit | 9.0 ns | 12.8 ns | 21.7 ns |

- The ranking needs the 8 largest of 49 keys. The 128-bit code puts 48 squares in six vectors
  of eight 16-bit keys (swing above own gain), sorts each of the eight columns with a network
  of 12 comparisons, merges the columns in three bitonic rounds that keep each comparison
  eight keys wide, and inserts the last square at its rank. A swing above 255 does not fit
  the key; such a board goes to the portable code, as in the 512-bit code.
- Compiling the portable code with `-msimd128` changes nothing: 264 ns, measured before this
  work.
- The first 128-bit version took 41 ns in WebAssembly. Emscripten's code loaded all 64 weight
  vectors before the first multiply, and V8's machine code for it held about 180 moves to and
  from the stack. Storing the 16 input pairs in an array and keeping the loop over them rolled
  brought the layer to 29 ns.
- No gain, or a loss, in WebAssembly: the weighted sum of the units in double precision
  (30.2 ns), the loop unrolled by two (29.6 ns), multiplying 32-bit values by shifts instead
  of `_mm_mul_epi32`, which Emscripten turns into two shuffles and a widening multiply
  (30.7 ns), and reversing keys with one byte shuffle instead of three lane shuffles (ranking
  12.6 ns instead of 11.6). Emscripten emits each shuffle as written and does not combine
  them, so shuffles of whole 32-bit lanes are the cheap ones.
- Unexpected: natively the 128-bit code is faster than the 512-bit code on this machine,
  21.7 ns against 31.0, all of it in the ranking (9.0 ns against 20.7). The entry above
  measures what the 128-bit ranking does for the native search.
- Both builds give the same answers as 0.7.0's file, progress reports and node counts
  included, on 464 requests (7x7 searches to a fixed depth, errors, and 5x5 positions) with
  each of four nets in Node, and on 40 fixed-depth searches in Chromium, WebKit, and Firefox.

## 2026-12-04: how fast is the layer of `pattern-gain-v2` in a browser?

About half the speed of a net without it: 0.54 of the positions a second, where the native
release build gets 0.89. Found while timing the browser package for 0.7.0; nothing was changed
for it.

Positions searched in 1,000 ms, median of five searches, each on a new engine (Node 24;
Chromium 151 and WebKit 26.5 in a Worker give the same shares):

| Package | Net | After `d4 c3` | 10 stones on the board |
|---|---|---:|---:|
| 0.4.0 | built-in `run1/g002` | 5.38M | 5.24M |
| 0.6.1 | built-in `run2/g000` | 2.92M (0.54) | 2.82M (0.54) |
| 0.7.0 | built-in `run2/g000` | 2.92M (0.54) | 2.84M (0.54) |
| 0.7.0 | `run1/g002` given as `net` | 5.40M (1.00) | 5.32M (1.02) |

- The engine code costs nothing in the browser: with a `pattern-gain-v1` net the current
  package searches what 0.4.0 does.
- The layer costs 46% there and 11% natively. The native release build runs it with 512-bit
  vector instructions; the browser package runs the portable code, one unit after another.
- `run2/g000` passed its gate natively at equal time, so with 0.89 of g002's speed. Whether it
  is still the stronger net at 0.54 has not been tested.

What could be tried: the layer with WebAssembly's 128-bit vector instructions, which every
current browser has; or a match between the two nets in a build without the 512-bit code, at
equal time, to learn whether the browser should keep g000 at all. A site can already choose:
`createEngine({ net })` takes `run1/g002`.

## 2026-12-04: how small can the solution of the 5x5 board be made for a browser?

2.7 MB, with no wait longer than about a second. The database of every 5x5 position is
162 GB, one byte for each of 162 billion positions. A browser needs a table of the early
positions and a search for the rest, so the question was where to cut and how small the table
packs. The two tables below were measured with the first packer and solver, before either was
in the repository.

| Table through | Positions | Packed | Unpacking in WebAssembly |
|---|---:|---:|---:|
| 7 stones | 2,651,273 | 0.55 MB | 0.4 s |
| 8 stones | 12,176,873 | 2.69 MB | 2.0 s |
| 9 stones | 44,506,583 | 9.35 MB | 8.6 s |

A table through K stones answers every position with fewer than K stones without searching.
The slowest request is then a position with K stones, where every move is searched. Exact
value of every move for the same 200 random positions at each count, median and worst:

| Stones | Native | WebAssembly |
|---:|---|---|
| 7 | 1.19 / 5.76 s | 1.83 / 9.26 s (Node 24) |
| 8 | 0.42 / 1.45 s | 0.64 / 2.36 s (Node 24) |
| 9 | 0.17 / 0.50 s | 0.25 / 0.75 s (Chromium 151), 0.23 / 0.69 s (WebKit 26.5) |
| 10 | 0.06 / 0.18 s | 0.09 / 0.27 s (Chromium 151) |

- Packing. A position's value is at least `gain(s) - value(position without stone s)` for every
  stone `s` of the last mover, and 43% to 49% of positions sit exactly on the largest of those
  bounds. Coding the distance above it with an adaptive range coder takes about 1.77 bits a
  position, against 4.6 for the values coded on their own; gzip of the plain bytes of the
  8-stone table is 6.9 MB.
- Not worth it: an upper bound from positions of the same ply would reach about 1.1 bits, but
  a real unpacker gets only 11% of that and runs 15 times slower. Two-move look-ahead, the
  parent's own distance, and the regret of the move played added nothing. Storing only who
  wins at one handicap would take 0.2 to 0.7 MB at 8 stones, but then no other handicap and no
  ranking of moves by points.
- Search. 96% of its cut-offs already come on the first move tried. Skipping the symmetry
  step gained nothing, and positions from near-perfect play take as long as random ones. At
  the first ply past the table, starting each move from the bound the table gives takes about
  a third off the typical time and half off the worst.
- WebAssembly has no bit-gather instruction. With a bit loop in its place the search ran at
  2.3 times the native time; with one multiplication per line, at 1.55 times.

Conclusion: the table stops at 8 stones.

As built, the package is faster than those tables: it unpacks the 8-stone table in 1.2 s, and
a position with 8 stones takes 0.45 s, 1.0 s at worst (a Worker in Chromium 151 and
WebKit 26.5; [solved-boards.md](solved-boards.md) has the full table). It searches one move
for each group of moves that turn or mirror into each other and starts each from the table's
bound. One more ply in the table would cut the worst wait from 1.0 s to 0.65 s for 6.7 MB
more to download and several seconds more to unpack.

- One analyzer must stay fast for as long as a page is open. The search's memory first kept
  the positions furthest from the end of the game, whatever analysis they came from, so the
  leftovers of old analyses filled it: 8-stone positions went from 0.4 s to 3 to 5 s after a
  hundred of them. Letting everything from earlier analyses give way first keeps the hundredth
  as fast as the first.
- 16 MiB of search memory is enough at 8 stones; more gains nothing, 8 MiB makes the worst
  position half again as slow. The package uses 32 MiB.

## 2026-11-21: why do turned copies of a position get different labels?

Because tied moves are tried in square order, and since 0.5.0 that order can change a label.
`run2`'s first data, 640,000 positions labeled by `run1/g002` with 5,000,000 nodes, was
refused by the corpus check: repeated positions had to carry equal labels at equal depth.

- 602,490 positions are distinct up to turning and mirroring, and 8,069 of them occur more
  than once. In 635, two copies have different values at the same completed depth: by 1 point
  in 504, by 2 in 97, by 3 in 29, and by 4 in 5. They are early: 457 of the 635 are before
  ply 12, and none is after ply 30.
- No two labels that reached the end of the game differ (42% of the records did), and the
  same board never got two labels. Every difference is between a board and a turned or
  mirrored copy of it.
- The 0.5.0 build makes the same labels byte for byte (two shards, 4,000 positions), so the
  cause is in 0.5.0's label search, not in anything since.
- One pair, a position at ply 12 and its copy flipped along the diagonal: 7 and 6 with
  5,000,000 nodes, both at depth 13, and 6 and 6 when searched to depth 13 with every move
  in full (about 1.5 billion nodes each). All four searches choose the same move. After
  that move nine replies gain 2 points and one of them gets the fourth full-depth place:
  a different one on each board, because the flip changes their square order.

A full-depth search returns the same value in any move order, so before 0.5.0 the order only
cost time. With late moves reduced, it decides which moves are searched in full. The last
depth of a search that reaches the end of the game is searched in full, which is why exact
labels agree.

Conclusion: the rule now requires only exact labels to agree and counts the rest. A label
that differs between copies is no less accurate than its neighbours, only not unique: here
the full-depth value was 6 and one copy said 7. To make every copy's label equal, the label
tool can turn each position into one fixed orientation before searching, which costs nothing
per search. That changes labels, so it belongs before a generation is labeled.

## 2026-11-21: is the built `pattern-gain-v2` what the exploration measured?

Yes, in accuracy and in speed. The repository's trainer (suite `pattern-gain-v2`, method
`lookup`) on `run1`'s g002 data misses the label by 3.080 points on the validation positions,
3.075 once rounded to the net's integers. The exploration had 3.075, and the frozen suite
gives 3.463 on the same positions. Training took 61 seconds; the best step was 3,925 of
4,000, and the curve is flat from about step 2,000.

- The engine and the training tools agree exactly. The release build evaluated 300,000 of
  that data's positions and 28,672 turned and mirrored copies with the values the training
  tools' integer arithmetic gives. The portable code gives the vector code's values on the
  reference net's 1,000 positions and on random inputs at the limits a net may hold.
- A net with the layer searches 0.89 of 0.5.0's positions a second from `development-v2`
  openings and 0.90 from positions at ply 20, at 500,000 nodes a move on one core. The
  exploration's code had 0.88.
- `run1/g002` searches on the new build as on 0.5.0. Six searches of 3,000,000 nodes from ply
  20 printed the same output byte for byte, in 26.27 billion instructions against 26.30
  billion. Over six alternating runs the new build took 0.4% more cycles and 0.6% less time,
  less than runs of one build differ by. This needed the evaluation's shared parts forced
  inline: left to the compiler, the old net lost about 1%.

Conclusion: the gate of `run2/g000` against `run1/g002`, both on one build, compares the two
nets and nothing else. What the layer has to earn back at 100 ms a move is its own tenth of
the search speed.

## 2026-11-21: which larger net design is worth building?

One layer of 16 units over the gain inputs. An offline exploration from 2026-11-19 to
2026-11-21 fitted about sixty designs to `run1`'s g002 data (223,412 training positions, labeled
by `run1/g001`) with the trainer's loss and schedule, and compared each with today's design,
the control. It ran outside the repository, in `build/arch-pilot/` on the training machine;
its log, scripts and engine patches are there. Mean absolute error in points:

| Design | Parameters | Validation | Sealed test |
|---|---:|---:|---:|
| Control, `pattern-gain-v1` | 5,293 | 3.464 | 3.435 |
| Best stack of added tables: squares ranked by swing, 2x2 windows, five line knots | | 3.250 | 3.227 |
| Control + a layer of 16 over the 19 gain summaries | | 3.217 | |
| + 12 ranking features of the squares' gains (the design built) | 7,805 | 3.075 | |
| + 7 count features of the same ranking ("mlp16") | 8,365 | 3.073 | 3.043 |
| mlp16 + open-line counts and 2x2 window tables ("arm 2") | 10,700 | 2.962 | 2.921 |
| A convolutional net, 2.8M parameters, mean of eight symmetric passes | 2.8M | 2.690 | |

What the rest of it showed:

- The gain is interaction between inputs. One learned table per input, the most an added
  table can do with the same inputs, reaches 3.357 where the layer reaches 3.073. Two units
  give most of the layer's gain, 32 units add under 0.02 to 16, a second layer and twice the
  steps add nothing. One vector per line pattern and 3x3 windows overfit at this data size.
- By plies 0-11 / 12-23 / 24-35 / 36-49 the control misses by 2.06 / 3.16 / 4.15 / 3.97,
  arm 2 by 1.86 / 2.80 / 3.62 / 3.19, and the convolutional net by 1.68 / 2.43 / 3.14 / 3.12.
  The layer brings the last plies level with the large net; what is left is before ply 36.
- More data helps the larger designs more: the last doubling of the data moved the control by
  0.06 and arm 2 by 0.10. Positions labeled by an older teacher cannot stand in for it:
  adding g001's data, labeled by v0.2, made the control 3.905.
- The convolutional net is no candidate for this engine. On one core it evaluates 390
  positions a second for one pass (2.857 for a single pass) against 3.1 million for g002.
- Against `run1/g002` on `development-v2`, 4,000 games on the same 2,000 openings each: arm 2
  scored 55.6% (95% interval 53.7% to 57.6%) at 500,000 nodes a move. At 100 ms a move it
  scored 51.5% (49.6% to 53.5%) with code that searched at 0.59 of g002's speed and 53.1%
  (51.2% to 55.1%) at 0.76. mlp16 scored 50.9% (49.1% to 52.7%) at 100 ms and 0.71 of the
  speed. So a design's evaluation gain is real in games, and search speed decides how much of
  it timed play keeps. The control, retrained and exported by the exploration's own code,
  scored 48.1% over 1,000 games at equal nodes (44.2% to 51.9%), so that code gave its nets
  no advantage.
- Search speed after an optimization pass (the layer in 16-bit integers, the ranking as a
  sorting network), as a share of 0.5.0's positions a second at 500,000 nodes a move on one
  core: the layer over the gain summaries alone 0.94, with the 12 ranking features 0.88,
  mlp16 0.85, arm 2 0.78. Counts of line segments by stones and length, read by the layer,
  bring the built design to 2.924 offline at 0.83 of the speed; they were not played.

Conclusion: build the layer over the gain summaries and the 12 ranking features as design
`pattern-gain-v2`. It keeps nearly all of mlp16's gain at the smallest cost in speed, and
none of its inputs has to be kept move by move. That exact design was never played; its
nearest played relative, mlp16, could not be told from g002 at 100 ms with slow code. The
sweeps behind the table used one seed each (a difference of 0.01 is about one standard
error). The first gate of `run2` is the test, with twice `run1`'s positions in a generation
because the larger designs were short of data. If it wins, segment counts are the next step.

## 2026-11-19: are labels from searches that reduce late moves worse?

Not on late positions, where exact results exist to check against, and more of them come out
exact. Searches with a node limit now reduce late moves as timed searches do, except at the
last depth, which they search once in full. 702 positions with 8 to 18 empty squares were
labeled in teacher mode with g002 at five node budgets, by the build before and by the new
one, and compared with exact labels of the same positions. The error is the mean distance
from the exact value in points, over the positions where neither build reached the end.

| Nodes | Reached the end, before | Reached the end, new | Error, before | Error, new | Depth, before | Depth, new |
|---:|---:|---:|---:|---:|---:|---:|
| 5,000 | 78 | 111 | 0.76 | 0.76 | 4.4 | 5.9 |
| 20,000 | 156 | 173 | 0.75 | 0.72 | 5.9 | 7.9 |
| 100,000 | 275 | 341 | 0.71 | 0.71 | 7.6 | 10.3 |
| 500,000 | 423 | 489 | 0.70 | 0.73 | 9.7 | 12.7 |
| 5,000,000 | 648 | 699 | | | | |

No label that reached the end differed from the exact one, in either build at any budget.
Where neither reached the end, the new labels come from searches 1.5 to 3 plies deeper and
are no closer to the exact value; they name the winner slightly more often at the larger
budgets (91.5% against 89.2% at 500,000 nodes, 88.1% against 87.3% at 100,000). Over 168
positions from all stages of the game, the same node count reached 2.0 plies deeper at 100,000
nodes and 2.8 at 5M, and took 13% to 15% longer. Searches with a depth limit, alone or with a
time or node limit, returned the same moves, scores and node counts as before on all 168, and
468 timed searches that finished were identical.

Conclusion: nothing here argues against labeling with reductions, and the gain that shows is
more exact labels, not better inexact ones. That says nothing about the first half of the
game, where no exact result is available and where most labels are; the first gate of the
next run is the test of that. Its first generation changes the labels and adds a generation
at once, so a loss there would not say which was at fault. The control would be a net taught
by the same parent with labels from the v0.4.0 engine.

## 2026-11-19: does a timed search play the end of the game exactly?

It did not. Searching the last depth a second time with every move at full depth fixes it and
is worth two to three games in a hundred on the balanced books. A timed search reduces late
moves at every depth, including the last, which reaches the end of the game; it then stopped
with time left and returned a result that was not exact. Two fixes were tried. A searches the
last depth in full instead of reduced. B finishes the reduced last depth, then searches it
again in full, and keeps the reduced result when time runs out. Each searched 720 positions
with 8 to 18 empty squares, 80 for each count, at 100 ms, and its move was checked against a
full search to the end:

| | Before | A | B |
|---|---:|---:|---:|
| Moves that lose points | 22 | 4 | 5 |
| The same, among searches whose full last depth finished | | 0 of 592 | 0 of 572 |
| Full last depth finished, 15 empty squares or fewer | | all | all |
| Full last depth finished, 16 empty squares | | 75 of 80 | 73 of 80 |
| Full last depth finished, 17 empty squares | | 37 of 80 | 19 of 80 |
| Any search of the last depth finished, 18 empty squares | 29 of 80 | 0 of 80 | 29 of 80 |
| Mean time, 16 empty squares | 34 ms | 57 ms | 64 ms |

A finishes its full search more often, because it does not spend time on the reduced last depth
first. Each then played the build before on `development-v2`, 4,000 games at 100 ms a move, on
the same openings:

| | Score | 95% interval | Pairs won outright | Pairs lost outright |
|---|---:|---:|---:|---:|
| A | 51.3% | 49.7% to 52.9% | 196 | 145 |
| B | 52.4% | 51.0% to 53.9% | 198 | 101 |

Opening by opening B scored 1.15 points more than A (standard error 0.62). The two play the
same move whenever the full search finishes. When it does not, A falls back to the depth before
the last, one depth less than the engine played before, and B falls back to the move the engine
played before. B passed its gate on `holdout-v2`, 371-331 over 702 games (52.8%, 95% interval
49.5% to 56.4%).

The table could not tell a score from a reduced search from one of a full search of the same
depth. Of 180 timed searches that finished their last depth, at 14 to 16 empty squares, 18
returned a score that was not exact, and a full-depth search on the same table straight
afterwards returned the same wrong score in all 18. Entries now mark scores from reduced
searches, and a search that reduces nothing takes only their move: 0 of 560 such searches were
inexact afterwards.

Conclusion: timed searches use B. Two things follow for later work. The full search throws away
every score the reduced depths stored, including those no reduction touched; marking only the
scores that depend on a reduced move would let it keep the rest and skip the second search when
nothing was reduced. That matters at 17 and 18 empty squares, where the second search mostly
does not finish. And if reductions move into fixed-node searches, the last depth must be
searched in full there too: a label is marked exact when its search reached the last depth,
which would no longer mean the score is exact. An unreduced 5M-node search reached the end of
the game in 4 of 6 positions with 18 empty squares and in none with 20 or more.

## 2026-11-18: do openings chosen for balance make a match say more?

Yes: the same difference between two engines shows as about twice the normalized Elo, which
is four to five times the evidence from a match of the same length. On the rule-generated
books the opening decides most games: over 41,000 games the first player won 61% and led by 8.1 points before the 5.5
handicap, the same opening gave nearly the same lead in different matches (correlation 0.99),
and one engine won both games of only 7% of pairs. Ways of choosing openings, each tested on
development openings it was not fitted on:

| Openings kept | Share kept | Pairs one engine won outright |
|---|---:|---:|
| All | 100% | 7.2% |
| Score gap centred on its even point (-3 to +1) | 91% | 7.6% |
| Depth-1 search predicts within 2 points | 20% | 23.4% |
| 200,000-node search predicts within 2 points | 20% | 26.1% |
| Two or more earlier games ended within 2 points | 17% | 32.6% |

The raw search over-rates the first player by about 3 points in openings of 2 to 6 plies and
about 1 point in longer ones, so the prediction is the score corrected by a line fitted for
each length. Books built with the 200,000-node rule were then played by the same two engines
as a match on the old development book, 4,000 games each:

| | Old development book | `development-v2` |
|---|---:|---:|
| Pairs one engine won outright | 9.1% | 32.3% |
| First player wins | 60.5% | 51.4% |
| Better engine's score | 52.8% | 60.5% |
| Better engine's margin per game | +0.59 | +0.61 |
| Normalized Elo | 46 | 98 |

On the 2,000 `development-v2` openings of that match, none of which the correction was fitted
on, the first player's lead was -0.05 + 0.99 times the predicted lead. The books hold up the
same way when the two sides differ by net instead of by search: g002 against g001 on one
build, 2,000 games on each book:

| | Old development book | `development-v2` |
|---|---:|---:|
| Pairs one engine won outright | 8.8% | 29.4% |
| First player wins | 62.3% | 52.7% |
| g002's score | 52.2% | 57.9% |
| g002's margin per game | +0.52 | +0.44 |
| Normalized Elo | 37 | 75 |

Conclusion: gates use the balanced books by default from here on, with the alternative left
at 20 normalized Elo. A score on one book cannot be compared with a score on the other. With the gate's alternative left at 20 normalized Elo, the
log-likelihood ratio grew 2.3 times as fast on the balanced book in both pairs of matches, so
a real improvement is accepted that much sooner; a change with no effect takes as long to
reject as before, and the gate passes differences half as large. An alternative of 40 on the
balanced books is the same real difference as 20 on the old ones and, computed from these
pair results, decides either way in about a quarter of the games. An opening's lead correlated
0.94 to 0.96 between neighbouring generations and 0.85 between v0.2 and g002, so refit the
correction and regenerate after a large change. The first player's lead did not move with
three times the thinking time (-0.13 points, standard error 0.07), which puts the even
handicap for engines of this strength near 7.5.

## 2026-11-18: which search changes add strength at a fixed time?

Searching late moves less deeply does; the others tried do not. Each change played the build
with the faster search on the development book at 100 ms a move, with fixed-length matches.

| Change | Games | Score | 95% interval |
|---|---:|---:|---:|
| Moves after the fourth 2 plies shallower | 4,000 | 53.0% | 52.0% to 54.2% |
| The same, a second match | 4,000 | 52.7% | 51.7% to 53.9% |
| The same, at 300 ms a move | 1,000 | 53.4% | 51.7% to 55.6% |
| 1 ply shallower, 2 from the twelfth move | 4,000 | 52.8% | 51.7% to 54.0% |
| 1 ply shallower | 3,000 | 51.8% | 50.7% to 53.1% |
| Order moves by cutoff history before gain | 4,000 | 50.9% | 50.1% to 51.9% |
| Keep the best move of an unfinished iteration | 4,000 | 50.5% | 49.6% to 51.5% |
| Let a new search overwrite older table entries | 4,000 | 50.2% | 49.8% to 50.7% |

A reduced move that beats the best so far is searched again in full. In 1,000-game
screenings, starting reductions at depth 4 instead of 3, reducing after three or six moves
instead of four, and sparing moves that gain 4 or more did not help. The first row then passed
its gate on the holdout book, 204-182 over 386 games (52.8%, 95% interval 50.3% to 56.3%).
Fixed-node and fixed-depth searches are unchanged, so labels are too.

Ordering by history first needs 23% to 25% fewer nodes to reach the same depth, but it changes
fixed-node searches and so labels, and on top of the reductions it scored 50.7% over 2,000
games (49.4% to 52.2%). Conclusion: more reduction was better at every step, so 3 plies is
worth trying. History-first ordering belongs at the start of a run, where labels start fresh.
So does trying the reductions in fixed-node searches: whether they give better labels for the
same nodes is not measured. The check is to label a sample both ways and compare both with
exact results late in the game.

## 2026-11-18: what does a faster search with the same results buy?

A third less labeling time and a small gain in games. Two changes were measured together:
updating the evaluator's inputs move by move instead of recomputing them at every position,
and starting to load a position's table entry before it is needed. An audit measured them
alone at 1.51 and 1.06 times the speed.

| Measurement | Result |
|---|---:|
| Search to 1M nodes, 40 positions, 64 MiB table | 1.56 times as fast |
| Same with a 16 MiB table | 1.58 times as fast |
| Moves, scores, depths, and node counts that differ | 0 |
| Labeling 2,000 positions of g002 at 5M nodes | 188 s to 122 s, labels byte for byte the same |
| Games at 100 ms a move against the build before | 780-740 over 1,520 (51.3%, 95% interval 49.6% to 53.1%) |

Large pages for the table added 1.3% to 1.9% on top, about the size of the measurement
noise, and were left out. Conclusion: at 100 ms a move, 1.56 times the speed is worth about
one game in a hundred. More strength at a fixed time has to come from searching fewer
positions per ply, which changes what the engine plays and needs its own gates.

## 2026-11-17: do the gains of g001 and g002 add up against v0.2?

No. g001 and g002 each played v0.2 for 1,000 games on the same 500 openings.

| Against v0.2 | g001 | g002 |
|---|---:|---:|
| Result | 677-323 | 660-340 |
| Score | 67.7% | 66.0% |
| 95% interval | 64.5% to 71.4% | 62.8% to 69.7% |
| Average score margin per game | +5.37 | +4.93 |

Opening by opening, g002 scored 1.7 percentage points less than g001 (standard error 0.9)
and its margin was 0.43 points a game smaller (standard error 0.13). g002 beats g001 when
the two play each other, but against v0.2 it is no better than g001 and slightly worse by
margin. Conclusion: beating its parent does not show that a generation is stronger against
other opponents. Compare a new generation with an older one as well before counting it as
progress.

## 2026-11-17: does a net taught by g001 beat g001?

Yes, but by much less than g001 beat v0.2. `run1/g002`, whose data is 303,534 positions from
40,000 generated games all labeled by g001, beat g001 204-182 over 386 games (52.8%, 95%
interval 50.3% to 56.3%).

| | g001 against v0.2 | g002 against g001 |
|---|---:|---:|
| Games until the gate decided | 136 | 386 |
| Score | 66.2% | 52.8% |
| Paired openings won both / split / lost both | 22 / 46 / 0 | 12 / 180 / 1 |
| Sealed-test MAE against its own teacher's labels | 3.909 | 3.443 |

g002 fits g001's labels more closely than g001 fit v0.2's, but that does not compare their
strength, because the labels differ. Conclusion: the gain per generation of this design is
shrinking fast, as the teacher comparison of 2026-11-16 predicted. Whether a `g003` would
still pass its gate is open.

## 2026-11-17: does loading the net from a file cost search speed?

No, after two fixes. Measured by fixed-node searches, old and new engines interleaved, with
identical moves, scores, and node counts.

| Build | New against old, paired median |
|---|---:|
| Native, built-in net | 1.000 to 1.002 |
| Native, net from a file | 0.996 to 1.003 |
| Browser package | 1.031 to 1.040 |

- Reading the phase knots from the file made the interpolation's divisions non-constant and
  cost about 0.6% native speed. The knots are now fixed by the design; a net with other knots
  needs a new design.
- Reading weights from loaded tables cost the browser package 1 to 2%. Storing line weights
  by knot and summing only the two knots a position's ply lies between removed that loss
  and more.

## 2026-11-16: is `run1/g001` a better teacher than v0.2?

Slightly, where it can be checked. 1,962 of g001's training positions were relabeled with
g001 as teacher and compared with the labels g001 was trained on, and with exact results
where both searches solved the position.

| | Hand-written evaluator to v0.2 | v0.2 to g001 |
|---|---:|---:|
| Positions solved exactly by both | 40% | 42% |
| Average label change on the rest | 11.2 | 4.6 |
| Predicted winner flips | 18% | 9% |
| Error against exact results at moves 28 to 30 | 8.1 to 1.8 | 1.7 to 1.5 |
| Correct winner at moves 28 to 30 | 92.6% to 97.5% | 96.4% to 98.2% |

Earlier in the game the labels still move by 6 to 7.5 on average, which cannot be checked
against exact results. Conclusion: a `g002` taught by g001 should gain less than g001 did,
and may tie it.

## 2026-11-16: would more training steps or more data have helped g001?

No. g001's best checkpoint was its last step, and its training error was below its
validation error, which suggested both. Measured on g001's data:

| Step limit | Stopped at | Validation MAE | Sealed-test MAE |
|---|---:|---:|---:|
| 2,000 (as trained) | 2,000 | 3.9638 | 3.9131 |
| 20,000 | 3,325 | 3.9630 | 3.9128 |

| Training positions | Validation MAE |
|---:|---:|
| 28,000 | 4.452 |
| 55,000 | 4.148 |
| 111,000 | 4.026 |
| 222,000 (all) | 3.964 |

Each doubling of the data gives about half the gain of the one before, so another doubling
(a two-generation window) would give about 0.03, less if the older data carries a weaker
teacher's labels. Conclusion: this design is close to the best it can do on these labels.
Gains come from better labels or a larger design, not from longer training or more data.

## 2026-11-16: does a net taught by v0.2 beat v0.2?

Yes. `run1/g001`, whose data is 302,842 positions from 40,000 generated games all labeled
by v0.2, beat v0.2 90-46 over 136 games (66.2%, 95% interval 58.3% to 75.7%), winning
both games of 22 paired openings and losing both of none.

## 2026-11-16: does lookup training match dense training?

Yes. On v0.2's 189,246 training positions, validation MAE was 4.4280 dense and 4.4271
lookup, and each method repeats bit for bit on this GPU. Dense on the GPU and dense on the
CPU differ from each other as much as dense and lookup do. Lookup needs about 3.3 KB of host
memory per position against about 21 KB for dense, which stops fitting this machine between
1 and 1.5 million positions (`docs/training-workflow.md` has the full table). Conclusion:
`run1` trains with lookup.

## 2026-11-14: does the training pipeline reproduce v0.2?

Yes. A pipeline reproduction of v0.2 reached sealed-test MAE 4.929 against v0.2's 4.940
and played even with it (49.8% over 1,308 games). Its recipe was retired, and v0.2 became
generation `g000` of `run1`.
