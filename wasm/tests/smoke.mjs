import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFile, stat } from "node:fs/promises";
import { dirname } from "node:path";
import { pathToFileURL } from "node:url";

const [
  loaderPath,
  packagePath,
  wasmPath,
  expectedVersion,
  defaultNetPath,
  layerNetPath,
  segmentNetPath,
  potentialNetPath,
  tablePath,
  netSearchesPath,
  mctsNetSearchesPath,
  mctsV3NetPath,
  mctsV4NetPath,
  mctsV5NetPath,
] = process.argv.slice(2);
assert(loaderPath, "loader path is required");
assert(packagePath, "package path is required");
assert(wasmPath, "WASM path is required");
assert(expectedVersion, "expected version is required");
assert(defaultNetPath, "default net path is required");
assert(segmentNetPath, "path of the segment reference net is required");
assert(potentialNetPath, "path of the potential reference net is required");
assert(layerNetPath, "path of a net with a layer is required");
assert(tablePath, "5x5 table path is required");
assert(netSearchesPath, "path of the packaged nets' searches is required");
assert(mctsNetSearchesPath, "path of the packaged MCTS nets' searches is required");
assert(mctsV3NetPath, "path of the mcts-v3 reference net is required");
assert(mctsV4NetPath, "path of the mcts-v4 reference net is required");
assert(mctsV5NetPath, "path of the mcts-v5 reference net is required");

const packageMetadata = JSON.parse(await readFile(packagePath, "utf8"));
assert.equal(packageMetadata.name, "@poe2/engine-wasm");
assert.equal(packageMetadata.version, expectedVersion);
assert((await stat(wasmPath)).size > 0, "WASM asset must not be empty");

const { default: createEngine, EngineLoadError } = await import(pathToFileURL(loaderPath).href);
const packagedEngine = await createEngine();
assert.equal(packagedEngine.analyze({ moves: "a1", searchTimeMs: 10 }).error.code, "invalid_history");

const engine = await createEngine({ wasmUrl: wasmPath });
const engineVersion = packageMetadata.version;

assert.deepEqual(engine.analyze(null), {
  ok: false,
  error: {
    code: "invalid_request",
    message: "request must be an analysis request object",
    field: "request",
  },
  engineVersion,
  apiVersion: 1,
});

const moves = [];
for (let index = 0; index < 45; index += 1) {
  const row = Math.floor(index / 7);
  const col = index % 7;
  moves.push(`${String.fromCodePoint("a".codePointAt(0) + col)}${String(row + 1)}`);
}

const request = { moves, searchTimeMs: 5000, maxDepth: 2 };
const first = engine.analyze(request);
assert.deepEqual(
  {
    ok: first.ok,
    bestMove: first.bestMove,
    evaluationHalfPoints: first.evaluationHalfPoints,
    completedDepth: first.completedDepth,
    nodes: first.nodes,
    principalVariation: first.principalVariation,
    engineVersion: first.engineVersion,
    apiVersion: first.apiVersion,
  },
  {
  ok: true,
  bestMove: "g7",
  evaluationHalfPoints: 38,
  completedDepth: 2,
  nodes: 16,
  principalVariation: ["g7", "f7"],
  engineVersion,
  apiVersion: 1,
  },
);
// Four squares are empty: two plies and the last two placements are the whole game.
assert.equal(first.exact, true);
assert.equal(first.lines[0].exact, true);
const cutShort = engine.analyze({ ...request, maxDepth: 1 });
assert.equal(cutShort.exact, false);
assert.equal(cutShort.lines[0].exact, false);
assert.equal(first.lines.length, 1);
assert.equal(first.lines[0].rank, 1);
assert.equal(first.lines[0].move, first.bestMove);
assert.equal(first.lines[0].evaluationHalfPoints, first.evaluationHalfPoints);
assert.deepEqual(first.lines[0].principalVariation, first.principalVariation);
assert(first.lines[0].equivalentMoves.includes(first.bestMove));

const second = engine.analyze(request);
assert.deepEqual(second, { ...first, nodes: 2 });

const updates = [];
const multiResult = engine.analyze(
  { ...request, multiPv: 3 },
  {
    onProgress(update) {
      updates.push(update);
    },
  },
);
assert.deepEqual(
  updates.map((update) => update.completedDepth),
  [1, 2],
);
assert.deepEqual(
  updates.map((update) => update.exact),
  [false, true],
);
assert(multiResult.lines.every((line) => line.exact));
assert.deepEqual(multiResult, updates.at(-1));

// A timed search reports its last depth twice: an estimate, then every move in full.
const timedUpdates = [];
const timedResult = engine.analyze(
  { moves: moves.slice(0, 41), searchTimeMs: 60000, multiPv: 2 },
  {
    onProgress(update) {
      timedUpdates.push(update);
    },
  },
);
assert.deepEqual(
  timedUpdates.map((update) => [update.completedDepth, update.exact]),
  [[1, false], [2, false], [3, false], [4, false], [5, false], [6, false], [6, true]],
);
assert.deepEqual(timedResult, timedUpdates.at(-1));
assert.equal(timedResult.exact, true);
assert(timedResult.lines.every((line) => line.exact));
assert.equal(multiResult.lines.length, 3);
assert.equal(multiResult.bestMove, multiResult.lines[0].move);
assert.equal(multiResult.evaluationHalfPoints, multiResult.lines[0].evaluationHalfPoints);
assert.deepEqual(multiResult.principalVariation, multiResult.lines[0].principalVariation);
for (let index = 1; index < multiResult.lines.length; index += 1) {
  assert(
    multiResult.lines[index - 1].evaluationHalfPoints <=
      multiResult.lines[index].evaluationHalfPoints,
    "Player 2 lines must remain in engine preference order",
  );
}

const malformed = engine.analyze({ moves: ["h1"], searchTimeMs: 10 });
assert.equal(malformed.ok, false);
assert.equal(malformed.error.code, "malformed_history_move");
assert.equal(malformed.error.moveIndex, 0);
assert.equal(malformed.error.move, "h1");

const nonStringMove = engine.analyze({ moves: [1], searchTimeMs: 10 });
assert.equal(nonStringMove.ok, false);
assert.equal(nonStringMove.error.code, "malformed_history_move");
assert.equal(nonStringMove.error.moveIndex, 0);

const illegal = engine.analyze({ moves: ["a1", "a1"], searchTimeMs: 10 });
assert.equal(illegal.ok, false);
assert.equal(illegal.error.code, "illegal_history_move");
assert.equal(illegal.error.reason, "occupied");

const invalidTime = engine.analyze({ moves: [], searchTimeMs: 1.5 });
assert.equal(invalidTime.ok, false);
assert.equal(invalidTime.error.code, "invalid_search_time");

const invalidDepth = engine.analyze({ moves: [], searchTimeMs: 10, maxDepth: 50 });
assert.equal(invalidDepth.ok, false);
assert.equal(invalidDepth.error.code, "invalid_max_depth");

for (const maxNodes of [0, -1, 1.5, "100", 2 ** 53, Number.NaN, Infinity, null]) {
  const invalidNodes = engine.analyze({ moves: [], searchTimeMs: 10, maxNodes });
  assert.equal(invalidNodes.ok, false);
  assert.equal(invalidNodes.error.code, "invalid_max_nodes");
  assert.equal(invalidNodes.error.field, "maxNodes");
  assert.equal(invalidNodes.error.message, "maxNodes must be an integer from 1 through 9007199254740991");
}

// A node limit stops the 7x7 search, and a new engine returns the same result for it every time:
// such a search runs on one thread, whatever the engine's threads (below).
const nodeLimited = { moves: ["d4", "a1", "c4"], searchTimeMs: 600000, maxNodes: 20000, multiPv: 2 };
const nodeLimitedResult = (await createEngine({ wasmUrl: wasmPath })).analyze(nodeLimited);
assert.equal(nodeLimitedResult.ok, true);
assert(nodeLimitedResult.nodes > 0 && nodeLimitedResult.nodes <= 20000);
assert(nodeLimitedResult.completedDepth >= 1);
assert.deepEqual((await createEngine({ wasmUrl: wasmPath })).analyze(nodeLimited), nodeLimitedResult);
// maxNodes needs no time limit; a request with neither is refused as before.
const untimed = { moves: nodeLimited.moves, maxNodes: 20000, multiPv: 2 };
assert.deepEqual((await createEngine({ wasmUrl: wasmPath })).analyze(untimed), nodeLimitedResult);
const unlimited = engine.analyze({ moves: [] });
assert.deepEqual(
  [unlimited.ok, unlimited.error.code, unlimited.error.field, unlimited.error.message],
  [false, "invalid_search_time", "searchTimeMs", "searchTimeMs must be a positive integer"],
);
// With search "mcts" an engine analyzes the 7x7 board by MCTS, on one thread unless asked for more.
// Its default evaluator, "policy-value", searches by PUCT with an MCTS net, the built-in one unless
// `net` gives another, and reports win rates only, no evaluation in points. Each MCTS net the
// package ships searches as natively (below, with mcts_net_searches.txt).
const { supportedSearches, supportedMctsEvaluators, mctsNets } = await import(
  pathToFileURL(loaderPath).href
);
assert.deepEqual(supportedSearches, ["minimax", "mcts"]);
assert.deepEqual(supportedMctsEvaluators, ["policy-value", "random-playouts"]);
assert(Object.isFrozen(supportedMctsEvaluators));
assert.equal(engine.info.search, "minimax");
const builtInMctsNet = mctsNets.find((net) => net.builtIn);
const builtInMctsNetBytes = new Uint8Array(await readFile(`${dirname(packagePath)}/${builtInMctsNet.file}`));
const policyValue = await createEngine({ wasmUrl: wasmPath, search: "mcts" });
assert.deepEqual(
  [policyValue.info.search, policyValue.info.evaluator, policyValue.info.threads, policyValue.info.hashMb],
  ["mcts", "policy-value", 1, 64],
);
assert.deepEqual(policyValue.info.designs, ["mcts-v0", "mcts-v1", "mcts-v2", "mcts-v3", "mcts-v4", "mcts-v5"]);
const builtInMctsNetInfo = {
  name: builtInMctsNet.name,
  id: builtInMctsNet.id,
  sha256: builtInMctsNet.sha256,
  design: builtInMctsNet.design,
};
assert.deepEqual(policyValue.info.net, builtInMctsNetInfo);
// At the standard through 0.17, 5.5 points, at which the native figures below were taken.
const mctsRequest = {
  moves: ["d4", "a1", "c4"],
  searchTimeMs: 600000,
  maxNodes: 20000,
  multiPv: 3,
  handicapHalfPoints: 11,
};
const policyUpdates = [];
const policyResult = policyValue.analyze(mctsRequest, { onProgress: (update) => policyUpdates.push(update) });
assert.deepEqual(
  [policyResult.ok, policyResult.nodes, policyResult.lines.length, policyResult.exact],
  [true, 20000, 3, false],
);
assert.equal(policyResult.evaluationHalfPoints, null);
assert(policyResult.lines.every((line) => line.evaluationHalfPoints === null && line.winRate > 0 && line.winRate < 1));
const playScore = (line) => 1 - line.winRate - 1 / Math.sqrt(line.visits); // Player 2 to move.
assert(policyResult.lines.every((line) => playScore(line) <= playScore(policyResult.lines[0])));
assert(policyResult.lines.every((line, index) => index < 2 || line.visits <= policyResult.lines[index - 1].visits));
assert(policyResult.lines.every((line) => line.principalVariation[0] === line.move));
// PUCT's first simulation judges the position itself and visits no move, so the first report
// comes at the second.
assert.equal(policyUpdates[0].nodes, 2);
assert.deepEqual(policyUpdates.at(-1), policyResult);
assert(policyUpdates.every((update, index) => index === 0 || update.nodes > policyUpdates[index - 1].nodes));
for (const options of [
  { evaluator: "policy-value" },
  { net: builtInMctsNetBytes },
  { evaluator: "policy-value", net: builtInMctsNetBytes },
]) {
  const sameNet = await createEngine({ wasmUrl: wasmPath, search: "mcts", ...options });
  assert.deepEqual(sameNet.info.net, policyValue.info.net);
  assert.deepEqual(sameNet.analyze(mctsRequest), policyResult);
  sameNet.dispose();
}
policyValue.reset();
assert.deepEqual(policyValue.analyze(mctsRequest), policyResult);
policyValue.dispose();
const policyThreads = await createEngine({ wasmUrl: wasmPath, search: "mcts", threads: 4 });
assert.equal(policyThreads.info.threads, 4);
const threadedPolicy = policyThreads.analyze(mctsRequest);
assert.deepEqual(
  [threadedPolicy.ok, threadedPolicy.nodes, threadedPolicy.lines.length, threadedPolicy.evaluationHalfPoints],
  [true, 20000, 3, null],
);
policyThreads.dispose();

// With evaluator "random-playouts" an engine searches as through 0.16.0 with search "mcts": by UCB1
// with random playouts, which give a mean margin too. A search with a simulation limit gives what
// the native engine gives: `poe2_mcts --selection ucb1 --value playout` with `go nodes 20000`
// after `position startpos handicap 11 moves d4 a1 c4` plays e4 with Player 2's win rate 0.3027
// and mean margin -28.30, depth 3.05, seldepth 4, and the principal variation e4 f2 c3 c1, after 29
// progress lines, the last at 11359 simulations. Evaluations and win rates are Player 1's.
const playouts = { wasmUrl: wasmPath, search: "mcts", evaluator: "random-playouts" };
const mcts = await createEngine(playouts);
assert.deepEqual([mcts.info.search, mcts.info.threads, mcts.info.hashMb], ["mcts", 1, 64]);
assert.equal(mcts.info.evaluator, "random-playouts");
assert.deepEqual(mcts.info.net, builtInMctsNetInfo);
const mctsUpdates = [];
const mctsResult = mcts.analyze(mctsRequest, { onProgress: (update) => mctsUpdates.push(update) });
assert.equal(mctsResult.ok, true);
assert.equal(mctsResult.bestMove, "e4");
assert.deepEqual(mctsResult.principalVariation, ["e4", "f2", "c3", "c1"]);
assert.deepEqual(
  [mctsResult.nodes, mctsResult.completedDepth, mctsResult.selectiveDepth, mctsResult.exact],
  [20000, 3.05, 4, false],
);
assert.equal(mctsResult.evaluationHalfPoints, 28);
assert(Math.abs(mctsResult.lines[0].winRate - (1 - 0.3027)) < 0.00005);
assert.equal(mctsResult.lines.length, 3);
assert(mctsResult.lines.every((line, index) => index === 0 || line.visits <= mctsResult.lines[index - 1].visits));
// Each line follows its own move's most visited replies; against a handicap of 5.5 points nothing draws.
assert(mctsResult.lines.every((line) => line.principalVariation[0] === line.move && line.principalVariation.length > 1));
assert(mctsResult.lines.every((line) => line.drawRate === 0));
// A report whenever another move becomes the most visited, then the result.
assert.deepEqual([mctsUpdates.length, mctsUpdates.at(-2).nodes, mctsUpdates[0].nodes], [30, 11359, 1]);
assert.deepEqual(mctsUpdates.at(-1), mctsResult);
assert(mctsUpdates.every((update, index) => index === 0 || update.nodes > mctsUpdates[index - 1].nodes));
assert(mctsUpdates.slice(1, -1).every((update, index) => update.bestMove !== mctsUpdates[index].bestMove));
assert.deepEqual((await createEngine(playouts)).analyze(mctsRequest), mctsResult);
// The next analysis continues the tree, as the native engine's next search does: e4 had 4,202 of
// the 20,000 visits, and the first report comes after one more simulation.
const nextUpdates = [];
const next = mcts.analyze(
  { ...mctsRequest, moves: [...mctsRequest.moves, "e4"] },
  { onProgress: (update) => nextUpdates.push(update) },
);
assert.deepEqual([next.bestMove, next.principalVariation, next.nodes], ["e5", ["e5", "f6", "e2", "g1"], 20000]);
assert.deepEqual(nextUpdates.map((update) => update.nodes), [4203, 4367, 10061, 11880, 18506, 20000]);
mcts.reset();
assert.deepEqual(mcts.analyze(mctsRequest), mctsResult);
mcts.reset();
assert.deepEqual(
  mcts.analyze({ moves: mctsRequest.moves, maxNodes: 20000, multiPv: 3, handicapHalfPoints: 11 }),
  mctsResult,
);
// MCTS searches the same whatever it reports, so it may report every move: the first three lines
// are those of the request for three, and no turn or mirror keeps d4, a1, and c4 in place.
mcts.reset();
const everyLine = mcts.analyze({ ...mctsRequest, multiPv: 49 });
assert.equal(everyLine.lines.length, 46);
assert.deepEqual({ ...everyLine, lines: everyLine.lines.slice(0, 3) }, mctsResult);
const tooManyLines = mcts.analyze({ ...mctsRequest, multiPv: 50 });
assert.deepEqual(
  [tooManyLines.ok, tooManyLines.error.code, tooManyLines.error.message],
  [false, "invalid_multi_pv", "multiPv must be an integer from 1 through 49"],
);
// maxDepth stops MCTS at the simulation that brings its average depth there.
mcts.reset();
const shallow = mcts.analyze({ ...mctsRequest, maxDepth: 2 });
assert(shallow.completedDepth === 2 && shallow.nodes < 20000);
mcts.reset();
assert.deepEqual(mcts.analyze({ ...mctsRequest, maxNodes: shallow.nodes }), shallow);
const hopeless = mcts.analyze({ ...mctsRequest, handicapHalfPoints: 1000 });
assert(hopeless.lines.every((line) => line.winRate === 0 && line.evaluationHalfPoints < 0));
const drawable = mcts.analyze({ ...mctsRequest, handicapHalfPoints: 10 });
assert(drawable.lines.some((line) => line.drawRate > 0));
assert(drawable.lines.every((line) => line.winRate - line.drawRate / 2 >= 0 && line.winRate + line.drawRate / 2 <= 1));
assert.equal(
  ["visits", "winRate", "drawRate"].some((key) => key in nodeLimitedResult.lines[0]) || "selectiveDepth" in nodeLimitedResult,
  false,
);
for (const search of ["MCTS", "", null, 1]) {
  await assert.rejects(createEngine({ wasmUrl: wasmPath, search }), TypeError);
}
// Random playouts read no net, so one given with them is refused rather than ignored.
await assert.rejects(createEngine({ ...playouts, net: builtInMctsNetBytes }), TypeError);
mcts.dispose();
// On threads they share the tree, and a search with maxNodes stops at exactly that many visits.
const mctsThreads = await createEngine({ ...playouts, threads: 4 });
assert.equal(mctsThreads.info.threads, 4);
const threaded = mctsThreads.analyze(mctsRequest);
assert.deepEqual([threaded.ok, threaded.nodes, threaded.lines.length], [true, 20000, 3]);
mctsThreads.dispose();
const mctsWithout7x7 = await createEngine({ wasmUrl: wasmPath, search: "mcts", boardSizes: [3] });
assert.deepEqual([mctsWithout7x7.info.search, mctsWithout7x7.info.hashMb, mctsWithout7x7.info.threads], ["mcts", 0, 1]);
mctsWithout7x7.dispose();

const cutShortByNodes = engine.analyze({ moves: [], searchTimeMs: 600000, maxNodes: 1 });
assert.equal(cutShortByNodes.ok, false);
assert.equal(cutShortByNodes.error.code, "search_incomplete");
assert.equal(cutShortByNodes.error.message, "maxNodes was reached before depth 1 completed");

for (const multiPv of [0, 6, 1.5, "2"]) {
  const invalidMultiPv = engine.analyze({ moves: [], searchTimeMs: 10, multiPv });
  assert.equal(invalidMultiPv.ok, false);
  assert.equal(invalidMultiPv.error.code, "invalid_multi_pv");
  assert.equal(invalidMultiPv.error.field, "multiPv");
}

const fiveLines = engine.analyze({ moves: [], searchTimeMs: 5000, maxDepth: 1, multiPv: 5 });
assert.equal(fiveLines.ok, true);
assert.equal(fiveLines.lines.length, 5);
assert(
  fiveLines.lines.reduce((count, line) => count + line.equivalentMoves.length, 0) >
    fiveLines.lines.length,
);

const oneMoveLeft = engine.analyze({
  moves: [...moves, "d7", "e7", "f7"],
  searchTimeMs: 5000,
  multiPv: 5,
});
assert.equal(oneMoveLeft.ok, true);
assert.equal(oneMoveLeft.lines.length, 1);
assert.deepEqual(oneMoveLeft.lines[0].equivalentMoves, ["g7"]);

const { NetLoadError } = await import(pathToFileURL(loaderPath).href);
const defaultNet = new Uint8Array(await readFile(defaultNetPath));
const sha256 = (bytes) => createHash("sha256").update(bytes).digest("hex");
// Replaces a changed file's integrity check, the SHA-256 of every preceding byte.
const resealed = (bytes) => {
  const copy = Uint8Array.from(bytes);
  const body = copy.subarray(0, copy.length - 32);
  copy.set(createHash("sha256").update(body).digest(), copy.length - 32);
  return copy;
};

assert.deepEqual(engine.info.designs, ["pattern-gain-v1", "pattern-gain-v2", "pattern-gain-v3", "pattern-gain-v4"]);
assert.equal(engine.info.engineVersion, engineVersion);
assert.equal(engine.info.apiVersion, 1);
assert.equal(engine.info.net.sha256, sha256(defaultNet));
const defaultDesign = new TextDecoder().decode(defaultNet.subarray(16, 48)).replace(/\0+$/, "");
assert.equal(engine.info.net.design, defaultDesign);
assert(engine.info.designs.includes(defaultDesign));
assert.match(engine.info.net.id, /^[0-9a-f]{12}$/);
assert(Object.isFrozen(engine.info) && Object.isFrozen(engine.info.net));

// The 7x7 table takes the largest power of two not above hashMb, 64 MiB unless it is given.
assert.equal(engine.info.hashMb, 64);
for (const [hashMb, tableMb] of [[1, 1], [100, 64], [2047, 1024], [2048, 2048]]) {
  const sized = await createEngine({ wasmUrl: wasmPath, hashMb });
  assert.equal(sized.info.hashMb, tableMb);
  assert.deepEqual(sized.analyze(request), first);
  sized.dispose();
}
for (const hashMb of [0, 2049, 1.5, "16", null, 2 ** 53]) {
  await assert.rejects(createEngine({ wasmUrl: wasmPath, hashMb }), TypeError);
}
// Node that lets a module have no more than 512 MiB of memory stands for a browser that will not
// give more: the engine is refused, and a smaller one is made as before. The script is CommonJS:
// Workers of threads inherit the process's options, and cannot start with --input-type.
const limitedMemory = `(async () => {
  const [loaderUrl, wasmUrl, threads] = process.argv.slice(1);
  const { default: createEngine, EngineLoadError } = await import(loaderUrl);
  const options = { wasmUrl, threads: Number(threads) };
  const refusal = await createEngine({ ...options, hashMb: 1024 }).then(() => "loaded", (error) =>
    error instanceof EngineLoadError ? { code: error.code, message: error.message } : String(error));
  const smaller = await createEngine({ ...options, hashMb: 256 });
  const result = smaller.analyze({ moves: [], searchTimeMs: 5000, maxDepth: 1 });
  console.log(JSON.stringify({ refusal, hashMb: smaller.info.hashMb, ok: result.ok }));
})()`;
const withLimitedMemory = (threads) =>
  JSON.parse(execFileSync(process.execPath, ["--wasm-max-mem-pages=8192", "-e", limitedMemory,
    pathToFileURL(loaderPath).href, wasmPath, String(threads)], { encoding: "utf8" }));
assert.deepEqual(
  withLimitedMemory(1),
  {
    refusal: {
      code: "out_of_memory",
      message: "could not load the engine: the engine's tables need 1024 MiB, more memory than it could get",
    },
    hashMb: 256,
    ok: true,
  },
);

const openingRequest = { moves: [], searchTimeMs: 5000, maxDepth: 1, multiPv: 3 };
const analyzeBoth = (fresh) => [fresh.analyze(request), fresh.analyze(openingRequest)];
const builtInResults = analyzeBoth(await createEngine({ wasmUrl: wasmPath }));
assert.deepEqual(builtInResults[0], first);
const shiftedView = new DataView(Uint8Array.of(7, ...defaultNet).buffer, 1);
for (const net of [defaultNet, defaultNet.buffer.slice(0), shiftedView]) {
  const loaded = await createEngine({ wasmUrl: wasmPath, net });
  assert.deepEqual(loaded.info, engine.info);
  assert.deepEqual(analyzeBoth(loaded), builtInResults);
}

// Intercepts start after the header, whose size depends on the design and is stored at byte 12,
// and the 3 + 5 knot bytes; ply 1 is the second.
const changed = Uint8Array.from(defaultNet);
const headerSize = new DataView(changed.buffer).getUint32(12, true);
const intercepts = new DataView(changed.buffer, headerSize + 8, 50 * 4);
for (let ply = 0; ply < 50; ply += 1) {
  intercepts.setInt32(ply * 4, intercepts.getInt32(ply * 4, true) + 3200, true);
}
const changedEngine = await createEngine({ wasmUrl: wasmPath, net: resealed(changed) });
assert.equal(changedEngine.info.net.sha256, sha256(resealed(changed)));
assert.equal(changedEngine.info.net.name, engine.info.net.name);
const changedOpening = analyzeBoth(changedEngine)[1];
assert.equal(changedOpening.ok, true);
assert.notEqual(changedOpening.evaluationHalfPoints, builtInResults[1].evaluationHalfPoints);

// A net with a layer searches here exactly as in the native engine, which gave these values
// (poe2_minimax --net <the reference net>, go depth 4).
const layerEngine = await createEngine({
  wasmUrl: wasmPath,
  net: new Uint8Array(await readFile(layerNetPath)),
});
assert.equal(layerEngine.info.net.design, "pattern-gain-v2");
assert.equal(layerEngine.info.net.name, "reference/pattern-gain-v2");
const layerResult = layerEngine.analyze({
  moves: "b6 c2 a3 b5 g4 a6 d4 d3 c4 e4 f5 c5 d5 e6 e5 c3 d2 f4 b3 d6".split(" "),
  searchTimeMs: 60000,
  maxDepth: 4,
});
assert.deepEqual(
  {
    bestMove: layerResult.bestMove,
    evaluationHalfPoints: layerResult.evaluationHalfPoints,
    completedDepth: layerResult.completedDepth,
    nodes: layerResult.nodes,
    principalVariation: layerResult.principalVariation,
  },
  {
    bestMove: "f3",
    evaluationHalfPoints: -2,
    completedDepth: 4,
    nodes: 4230,
    principalVariation: ["f3", "b4", "f6", "e3"],
  },
);
layerEngine.dispose();

const segmentEngine = await createEngine({
  wasmUrl: wasmPath,
  net: new Uint8Array(await readFile(segmentNetPath)),
});
assert.equal(segmentEngine.info.net.design, "pattern-gain-v3");
const segmentResult = segmentEngine.analyze({
  moves: "b6 c2 a3 b5 g4 a6 d4 d3 c4 e4 f5 c5 d5 e6 e5 c3 d2 f4 b3 d6".split(" "),
  searchTimeMs: 60000,
  maxDepth: 4,
});
assert.equal(segmentResult.bestMove, "f6");
assert.equal(segmentResult.evaluationHalfPoints, -4);
assert.equal(segmentResult.completedDepth, 4);
assert.equal(segmentResult.nodes, 3393);
assert.deepEqual(segmentResult.principalVariation, ["f6", "b4", "f3", "e2"]);
segmentEngine.dispose();

const potentialEngine = await createEngine({
  wasmUrl: wasmPath,
  net: new Uint8Array(await readFile(potentialNetPath)),
});
assert.equal(potentialEngine.info.net.design, "pattern-gain-v4");
const potentialResult = potentialEngine.analyze({
  moves: "b6 c2 a3 b5 g4 a6 d4 d3 c4 e4 f5 c5 d5 e6 e5 c3 d2 f4 b3 d6".split(" "),
  searchTimeMs: 60000,
  maxDepth: 4,
});
assert.equal(potentialResult.bestMove, "f6");
assert.equal(potentialResult.evaluationHalfPoints, -5);
assert.equal(potentialResult.completedDepth, 4);
assert.equal(potentialResult.nodes, 3485);
assert.deepEqual(potentialResult.principalVariation, ["f6", "f3", "e3", "b4"]);
potentialEngine.dispose();

// The evaluator of the engine before nets searches here exactly as in the native engine, which gave
// these values (poe2_minimax --evaluator two-ply-closure, go depth 4; the native test "WASM adapter
// analyzes with the two-ply closure, which reads no net" requires the same). It reads no net, so one
// given with it is refused rather than ignored, as is an evaluator of the other search.
const { supportedEvaluators } = await import(pathToFileURL(loaderPath).href);
assert.deepEqual(supportedEvaluators, ["pattern-gain", "two-ply-closure"]);
assert(Object.isFrozen(supportedEvaluators));
assert.equal(engine.info.evaluator, "pattern-gain");
assert.equal((await createEngine({ wasmUrl: wasmPath, evaluator: "pattern-gain" })).info.evaluator, "pattern-gain");
const closureEngine = await createEngine({ wasmUrl: wasmPath, evaluator: "two-ply-closure" });
assert.equal(closureEngine.info.evaluator, "two-ply-closure");
assert.deepEqual(closureEngine.info.net, engine.info.net);
const closureResult = closureEngine.analyze({
  moves: "d4 c3 e5 c5 d3 d5".split(" "),
  searchTimeMs: 60000,
  maxDepth: 4,
});
assert.deepEqual(
  {
    bestMove: closureResult.bestMove,
    evaluationHalfPoints: closureResult.evaluationHalfPoints,
    completedDepth: closureResult.completedDepth,
    nodes: closureResult.nodes,
    principalVariation: closureResult.principalVariation,
  },
  {
    bestMove: "c4",
    evaluationHalfPoints: -10,
    completedDepth: 4,
    nodes: 7005,
    principalVariation: ["c4", "e4", "e2", "c6"],
  },
);
closureEngine.dispose();
for (const evaluator of ["two-ply", "static", "", null, 1]) {
  await assert.rejects(createEngine({ wasmUrl: wasmPath, evaluator }), TypeError);
}
assert.equal(
  (await createEngine({ wasmUrl: wasmPath, evaluator: "pattern-gain", net: defaultNet })).info.evaluator,
  "pattern-gain",
);
for (const options of [
  { evaluator: "two-ply-closure", net: defaultNet },
  { evaluator: "two-ply-closure", search: "mcts" },
  { evaluator: "pattern-gain", search: "mcts" },
  { evaluator: "policy-value" },
  { evaluator: "random-playouts", search: "minimax" },
]) {
  await assert.rejects(createEngine({ wasmUrl: wasmPath, ...options }), TypeError);
}

// Every net the package ships is the file its manifest describes, and searches here exactly as the
// native engine searches with it, which gave the values in net_searches.txt (the native test "the
// browser package's nets search in it as natively" requires the same of them).
const { nets } = await import(pathToFileURL(loaderPath).href);
const [netSearchMoves, ...netSearches] = (await readFile(netSearchesPath, "utf8"))
  .split("\n")
  .filter((line) => line !== "" && !line.startsWith("#"));
assert(Object.isFrozen(nets));
assert.equal(nets.length, netSearches.length);
assert.equal(nets.filter((net) => net.builtIn).length, 1);
assert(packageMetadata.files.includes("nets.mjs"));
for (const net of nets) {
  assert(Object.isFrozen(net) && Object.isFrozen(net.gate));
  assert.deepEqual(Object.keys(net), ["name", "id", "sha256", "design", "file", "builtIn", "gate"]);
  assert.deepEqual(Object.keys(net.gate), ["against", "games", "scorePercent", "book"]);
  assert.equal(net.file, `./nets/${net.name.replace("/", "-")}.poe2net`);
  assert.equal(packageMetadata.exports[net.file], net.file);
  assert(packageMetadata.files.includes(net.file.slice("./".length)));
  const bytes = new Uint8Array(await readFile(`${dirname(packagePath)}/${net.file}`));
  assert.equal(sha256(bytes), net.sha256);
  assert.equal(net.builtIn, net.sha256 === engine.info.net.sha256);
  const netEngine = await createEngine({ wasmUrl: wasmPath, net: bytes });
  assert.deepEqual(netEngine.info.net, {
    name: net.name,
    id: net.id,
    sha256: net.sha256,
    design: net.design,
  });
  const result = netEngine.analyze({
    moves: netSearchMoves.split(" "),
    searchTimeMs: 60000,
    maxDepth: 4,
  });
  assert.equal(result.completedDepth, 4);
  assert.deepEqual(
    [
      net.name,
      result.bestMove,
      String(result.evaluationHalfPoints),
      String(result.nodes),
      ...result.principalVariation,
    ],
    netSearches.find((line) => line.startsWith(`${net.name} `))?.split(" "),
  );
  netEngine.dispose();
}

// Every MCTS net the package ships is likewise the file its manifest describes, and searches here
// exactly as the native engine searches with it, on one thread to 20,000 visits, which gave the
// values in mcts_net_searches.txt (the native test "the browser package's mcts nets search in it as
// natively" requires the same).
const [mctsNetSearchMoves, ...mctsNetSearches] = (await readFile(mctsNetSearchesPath, "utf8"))
  .split("\n")
  .filter((line) => line !== "" && !line.startsWith("#"));
assert(Object.isFrozen(mctsNets));
assert.equal(mctsNets.length, mctsNetSearches.length);
assert.equal(mctsNets.filter((net) => net.builtIn).length, 1);
for (const net of mctsNets) {
  assert(Object.isFrozen(net) && Object.isFrozen(net.gate));
  assert.deepEqual(Object.keys(net), ["name", "id", "sha256", "design", "file", "builtIn", "gate"]);
  assert.deepEqual(Object.keys(net.gate), ["against", "games", "scorePercent", "book"]);
  assert.equal(net.file, `./nets/${net.name.replace("/", "-")}.poe2net`);
  assert(!nets.some((minimaxNet) => minimaxNet.file === net.file));
  assert.equal(packageMetadata.exports[net.file], net.file);
  assert(packageMetadata.files.includes(net.file.slice("./".length)));
  const bytes = new Uint8Array(await readFile(`${dirname(packagePath)}/${net.file}`));
  assert.equal(sha256(bytes), net.sha256);
  assert.equal(net.builtIn, net.sha256 === builtInMctsNetInfo.sha256);
  const netEngine = await createEngine({ wasmUrl: wasmPath, search: "mcts", net: bytes });
  assert.deepEqual(netEngine.info.net, {
    name: net.name,
    id: net.id,
    sha256: net.sha256,
    design: net.design,
  });
  const result = netEngine.analyze({
    moves: mctsNetSearchMoves.split(" "),
    searchTimeMs: 600000,
    maxNodes: 20000,
  });
  const [name, bestMove, nodes, winRate, ...principalVariation] =
    mctsNetSearches.find((line) => line.startsWith(`${net.name} `))?.split(" ") ?? [];
  assert.deepEqual(
    [net.name, result.bestMove, String(result.nodes), ...result.principalVariation],
    [name, bestMove, nodes, ...principalVariation],
  );
  // The file gives the win rate to four decimals.
  assert(Math.abs(result.lines[0].winRate - Number(winRate)) <= 0.5e-4);
  netEngine.dispose();
}
// An mcts-v3 NNUE net searches here via WASM simd128 identically to native `poe2_mcts --net`
// (position startpos handicap 14 moves d4 a1 c4, go nodes 2000).
const mctsV3Engine = await createEngine({
  wasmUrl: wasmPath,
  search: "mcts",
  net: new Uint8Array(await readFile(mctsV3NetPath)),
});
assert.equal(mctsV3Engine.info.net.design, "mcts-v3");
assert.equal(mctsV3Engine.info.net.name, "reference/mcts-v3");
const mctsV3Result = mctsV3Engine.analyze({
  moves: ["d4", "a1", "c4"],
  searchTimeMs: 600000,
  maxNodes: 2000,
  handicapHalfPoints: 14,
});
assert.deepEqual(
  [mctsV3Result.ok, mctsV3Result.bestMove, mctsV3Result.nodes, ...mctsV3Result.principalVariation],
  [
    true,
    "e5",
    2000,
    "e5", "b2", "f6", "e3", "a6", "e4", "f1", "f3", "g6", "g1", "b1", "b4", "a3", "f7", "b3", "e6",
  ],
);
assert(Math.abs(mctsV3Result.lines[0].winRate - (1 - 0.5379)) <= 0.5e-4);
mctsV3Engine.dispose();
// So does an mcts-v4 net, whose policy residual has its own WASM simd128 path (the same search).
const mctsV4Engine = await createEngine({
  wasmUrl: wasmPath,
  search: "mcts",
  net: new Uint8Array(await readFile(mctsV4NetPath)),
});
assert.equal(mctsV4Engine.info.net.design, "mcts-v4");
assert.equal(mctsV4Engine.info.net.name, "reference/mcts-v4");
const mctsV4Result = mctsV4Engine.analyze({
  moves: ["d4", "a1", "c4"],
  searchTimeMs: 600000,
  maxNodes: 2000,
  handicapHalfPoints: 14,
});
assert.deepEqual(
  [mctsV4Result.ok, mctsV4Result.bestMove, mctsV4Result.nodes, ...mctsV4Result.principalVariation],
  [
    true,
    "e2",
    2000,
    "e2", "g4", "f3", "d5", "e4", "c5", "f5", "c3", "b3", "a4", "f6", "f4", "b4", "e7", "c2",
  ],
);
assert(Math.abs(mctsV4Result.lines[0].winRate - (1 - 0.5298)) <= 0.5e-4);
mctsV4Engine.reset();
// At 2,654 visits e2 leads by visits and b5 by mean. The play score favors f7.
const choice = mctsV4Engine.analyze({ ...mctsRequest, maxNodes: 2654, handicapHalfPoints: 14 });
assert.equal(choice.bestMove, "f7");
assert.deepEqual(choice.principalVariation, choice.lines[0].principalVariation);
assert.deepEqual(choice.lines.slice(0, 2).map((line) => [line.move, line.visits]), [["f7", 477], ["e2", 485]]);
assert(playScore(choice.lines[0]) > playScore(choice.lines[1]));
mctsV4Engine.dispose();

const mctsV5Engine = await createEngine({
  wasmUrl: wasmPath,
  search: "mcts",
  net: new Uint8Array(await readFile(mctsV5NetPath)),
});
assert.equal(mctsV5Engine.info.net.design, "mcts-v5");
assert.equal(mctsV5Engine.info.net.name, "reference/mcts-v5");
const mixed = mctsV5Engine.analyze({ ...mctsRequest, maxNodes: 2000, handicapHalfPoints: 14 });
assert.deepEqual(
  [mixed.ok, mixed.bestMove, mixed.nodes, ...mixed.principalVariation],
  [true, "g4", 2000, "g4", "c5", "e6", "g6", "b3", "e3", "c6", "d5", "f3", "a4", "e4", "c3", "d6", "a3"],
);
assert(Math.abs(mixed.lines[0].winRate - (1 - 0.5468)) <= 0.5e-4);
mctsV5Engine.dispose();

// A net is read by its own engine's search only.
for (const [options, reason] of [
  [
    { search: "mcts", net: defaultNet },
    `net design "${engine.info.net.design}" is not supported by this engine (supported: mcts-v0, mcts-v1, mcts-v2, mcts-v3, mcts-v4, mcts-v5)`,
  ],
  [
    { net: builtInMctsNetBytes },
    `net design "${builtInMctsNet.design}" is not supported by this engine (supported: pattern-gain-v1, ` +
      "pattern-gain-v2, pattern-gain-v3, pattern-gain-v4)",
  ],
]) {
  await assert.rejects(createEngine({ wasmUrl: wasmPath, ...options }), (error) => {
    assert(error instanceof NetLoadError);
    assert.equal(error.reason, reason);
    return true;
  });
}

const unsupportedDesign = Uint8Array.from(defaultNet);
unsupportedDesign.set(new TextEncoder().encode("pattern-gain-v9"), 16);
const damaged = Uint8Array.from(defaultNet);
damaged[200] ^= 1;
// A header size near 2^32 must not wrap the browser build's 32-bit length arithmetic.
const oversizedHeader = new Uint8Array(20);
oversizedHeader.set(defaultNet.subarray(0, 12));
new DataView(oversizedHeader.buffer).setUint32(12, 0xfffffff0, true);
for (const [net, reason] of [
  [Uint8Array.of(1, 2, 3), "not a PoE2 net file"],
  [defaultNet.subarray(0, 40), "net file is truncated"],
  [oversizedHeader, "net file is truncated"],
  [damaged, "net file is damaged: its integrity check does not match its contents"],
  [
    resealed(unsupportedDesign),
    'net design "pattern-gain-v9" is not supported by this engine (supported: pattern-gain-v1, ' +
      "pattern-gain-v2, pattern-gain-v3, pattern-gain-v4)",
  ],
]) {
  await assert.rejects(createEngine({ wasmUrl: wasmPath, net }), (error) => {
    assert(error instanceof NetLoadError);
    assert.equal(error.code, "invalid_net");
    assert.equal(error.reason, reason);
    assert.equal(error.message, `could not load net: ${reason}`);
    return true;
  });
}
for (const net of ["net.poe2net", [1, 2, 3], null]) {
  await assert.rejects(createEngine({ wasmUrl: wasmPath, net }), TypeError);
}

// Board sizes, handicaps and the solved 3x3 and 5x5 boards.
const { supportedBoardSizes, defaultHandicapHalfPoints, TableLoadError } = await import(
  pathToFileURL(loaderPath).href
);
assert.deepEqual(supportedBoardSizes, [3, 5, 7]);
assert(Object.isFrozen(supportedBoardSizes));
assert.deepEqual(defaultHandicapHalfPoints, { 3: 14, 5: 16, 7: 14 });
assert(Object.isFrozen(defaultHandicapHalfPoints));
assert.deepEqual(engine.info.boardSizes, [7]);
assert(Object.isFrozen(engine.info.boardSizes));
assert.deepEqual(packageMetadata.exports["./poe2-table-5x5.bin"], "./poe2-table-5x5.bin");
assert(packageMetadata.files.includes("poe2-table-5x5.bin"));

assert.deepEqual(engine.analyze({ moves: [], searchTimeMs: 10, boardSize: 5 }), {
  ok: false,
  error: {
    code: "unsupported_board_size",
    message: "this engine was created without the 5x5 board",
    field: "boardSize",
  },
  engineVersion,
  apiVersion: 1,
});
assert.equal(
  engine.analyze({ moves: [], searchTimeMs: 10, boardSize: 3 }).error.message,
  "this engine was created without the 3x3 board",
);
for (const boardSize of [0, 4, 6, 5.5, "5", null]) {
  const unsupported = engine.analyze({ moves: [], searchTimeMs: 10, boardSize });
  assert.equal(unsupported.ok, false);
  assert.equal(unsupported.error.code, "unsupported_board_size");
  assert.equal(unsupported.error.field, "boardSize");
  assert.equal(unsupported.error.message, "boardSize must be 3, 5, or 7");
}
for (const handicapHalfPoints of [-1, 1001, 0.5, "11", null]) {
  for (const boardSize of [undefined, 7]) {
    const invalidHandicap = engine.analyze({
      moves: [],
      searchTimeMs: 10,
      boardSize,
      handicapHalfPoints,
    });
    assert.equal(invalidHandicap.ok, false);
    assert.equal(invalidHandicap.error.code, "invalid_handicap");
    assert.equal(invalidHandicap.error.field, "handicapHalfPoints");
    assert.equal(
      invalidHandicap.error.message,
      "handicapHalfPoints must be an integer from 0 through 1000",
    );
  }
}

// A handicap shifts every 7x7 evaluation and changes nothing else; 14 is the default.
const shiftedBy = (result, shift) => ({
  ...result,
  evaluationHalfPoints: result.evaluationHalfPoints + shift,
  lines: result.lines.map((line) => ({
    ...line,
    evaluationHalfPoints: line.evaluationHalfPoints + shift,
  })),
});
const threeLines = { ...request, multiPv: 3 };
const standardHandicap = (await createEngine({ wasmUrl: wasmPath })).analyze(threeLines);
for (const handicapHalfPoints of [0, 11, 12, 1000]) {
  const fresh = await createEngine({ wasmUrl: wasmPath });
  assert.deepEqual(
    fresh.analyze({ ...threeLines, boardSize: 7, handicapHalfPoints }),
    shiftedBy(standardHandicap, 14 - handicapHalfPoints),
  );
}

const solved = await createEngine({ wasmUrl: wasmPath, boardSizes: [5] });
assert.deepEqual(solved.info.boardSizes, [5]);
assert.deepEqual(solved.info.net, engine.info.net);
assert.equal(solved.info.hashMb, 0);
assert.equal(solved.analyze({ moves: [], searchTimeMs: 10 }).error.message,
  "this engine was created without the 7x7 board");

// The empty 5x5 board is worth 8 points to Player 1, and every move is in one of six lines.
const solvedUpdates = [];
const empty5x5 = solved.analyze(
  { moves: [], searchTimeMs: 1, boardSize: 5, multiPv: 25, handicapHalfPoints: 0 },
  {
    onProgress(update) {
      solvedUpdates.push(update);
    },
  },
);
assert.equal(empty5x5.ok, true);
assert.deepEqual(
  empty5x5.lines.map((line) => [line.move, line.evaluationHalfPoints, line.equivalentMoves]),
  [
    ["c3", 16, ["c3"]],
    ["b2", 14, ["b2", "d2", "b4", "d4"]],
    ["c2", 14, ["c2", "b3", "d3", "c4"]],
    ["b1", 4, ["b1", "d1", "a2", "e2", "a4", "e4", "b5", "d5"]],
    ["c1", 4, ["c1", "a3", "e3", "c5"]],
    ["a1", -2, ["a1", "e1", "a5", "e5"]],
  ],
);
assert.deepEqual(
  empty5x5.lines.map((line) => line.rank),
  [1, 2, 3, 4, 5, 6],
);
assert(empty5x5.lines.every((line) => line.exact));
assert.equal(empty5x5.exact, true);
assert.equal(empty5x5.bestMove, "c3");
assert.equal(empty5x5.evaluationHalfPoints, 16);
assert.equal(empty5x5.completedDepth, 25);
assert.equal(empty5x5.nodes, 0);
assert.equal(empty5x5.engineVersion, engineVersion);
assert.equal(empty5x5.apiVersion, 1);

// The one progress report has every evaluation; the result only carries the best line on to
// the end of the game.
assert.equal(solvedUpdates.length, 1);
const [solvedUpdate] = solvedUpdates;
assert.equal(solvedUpdate.principalVariation.length, 8);
assert.equal(empty5x5.principalVariation.length, 25);
assert.equal(new Set(empty5x5.principalVariation).size, 25);
assert.deepEqual(empty5x5.principalVariation.slice(0, 8), solvedUpdate.principalVariation);
assert.deepEqual(empty5x5.lines[0].principalVariation, empty5x5.principalVariation);
assert.deepEqual(
  {
    ...solvedUpdate,
    principalVariation: empty5x5.principalVariation,
    lines: [
      { ...solvedUpdate.lines[0], principalVariation: empty5x5.principalVariation },
      ...solvedUpdate.lines.slice(1),
    ],
  },
  empty5x5,
);

// The limits are accepted and ignored, and the default handicap is the board's 8 points, so that
// perfect play draws.
const standard5x5 = solved.analyze({ moves: [], searchTimeMs: 1, maxDepth: 1, boardSize: 5 });
assert.equal(standard5x5.lines.length, 1);
assert.equal(standard5x5.bestMove, "c3");
assert.equal(standard5x5.evaluationHalfPoints, 0);
assert.equal(standard5x5.completedDepth, 25);
assert.deepEqual(standard5x5.principalVariation, empty5x5.principalVariation);
assert.deepEqual(
  solved.analyze({ moves: [], searchTimeMs: 1, boardSize: 5, handicapHalfPoints: defaultHandicapHalfPoints[5] }),
  solved.analyze({ moves: [], searchTimeMs: 1, boardSize: 5 }),
);

// Past the table the engine searches, and the best line's last position scores what it says.
const scoreOf = (stones) => {
  const has = (row, col) => stones.some((stone) => stone.row === row && stone.col === col);
  let score = 0;
  for (const { row, col } of stones) {
    let inLine = false;
    for (const [rowStep, colStep] of [[0, 1], [1, 0], [1, 1], [1, -1]]) {
      const continuesLine = has(row - rowStep, col - colStep);
      let length = 1;
      while (has(row + length * rowStep, col + length * colStep)) {
        length += 1;
      }
      inLine ||= continuesLine || length > 1;
      score += !continuesLine && length > 1 ? 2 ** (length - 1) : 0;
    }
    score += inLine ? 0 : 1;
  }
  return score;
};
const squareOf = (move) => ({ row: Number(move[1]) - 1, col: move.codePointAt(0) - 97 });
const tenStones = empty5x5.principalVariation.slice(0, 10);
const searched = solved.analyze({ moves: tenStones, searchTimeMs: 1, boardSize: 5, multiPv: 25 });
assert.equal(searched.ok, true);
assert(searched.nodes > 0);
assert.equal(searched.completedDepth, 15);
assert.equal(searched.evaluationHalfPoints, 0);
assert.equal(
  searched.lines.reduce((count, line) => count + line.equivalentMoves.length, 0),
  15,
);
const playedOut = [...tenStones, ...searched.principalVariation].map(squareOf);
assert.equal(playedOut.length, 25);
assert.equal(
  2 *
    (scoreOf(playedOut.filter((_, index) => index % 2 === 0)) -
      scoreOf(playedOut.filter((_, index) => index % 2 === 1))) -
    16,
  searched.evaluationHalfPoints,
);

for (const [solvedRequest, code, message] of [
  [{ moves: ["f1"] }, "malformed_history_move", "history move is not valid a1-e5 notation"],
  [{ moves: [5] }, "malformed_history_move", "each history move must be an a1-e5 string"],
  [{ moves: new Array(26).fill("a1") }, "invalid_history", "moves cannot contain more than 25 entries"],
  [{ moves: [], multiPv: 26 }, "invalid_multi_pv", "multiPv must be an integer from 1 through 25"],
  [{ moves: [], maxDepth: 50 }, "invalid_max_depth", "maxDepth must be an integer from 1 through 49"],
  [{ moves: [], maxNodes: 0 }, "invalid_max_nodes", "maxNodes must be an integer from 1 through 9007199254740991"],
  [{ moves: [], searchTimeMs: 0 }, "invalid_search_time", "searchTimeMs must be between 1 and 2147483647"],
  [{ moves: ["a1", "a1"] }, "illegal_history_move", "history move is illegal in the reconstructed position"],
]) {
  const refused = solved.analyze({ searchTimeMs: 1, boardSize: 5, ...solvedRequest });
  assert.equal(refused.ok, false);
  assert.equal(refused.error.code, code);
  assert.equal(refused.error.message, message);
}

// The table of the whole 3x3 game is in the engine file: an engine with the 3x3 board downloads
// nothing more and searches nothing. The empty board is worth 7 points to Player 1, and every move
// is in one of three lines.
const smallest = await createEngine({
  wasmUrl: wasmPath,
  boardSizes: [3],
  tableUrl: `${tablePath}.missing`,
});
assert.deepEqual(smallest.info.boardSizes, [3]);
assert.deepEqual([smallest.info.hashMb, smallest.info.threads], [0, 1]);
for (const boardSize of [5, 7]) {
  assert.equal(
    smallest.analyze({ moves: [], searchTimeMs: 1, boardSize }).error.message,
    `this engine was created without the ${boardSize}x${boardSize} board`,
  );
}
const smallestRequest = { moves: [], searchTimeMs: 1, boardSize: 3, multiPv: 9, handicapHalfPoints: 0 };
const smallestUpdates = [];
const empty3x3 = smallest.analyze(smallestRequest, {
  onProgress(update) {
    smallestUpdates.push(update);
  },
});
assert.equal(empty3x3.ok, true);
assert.deepEqual(
  empty3x3.lines.map((line) => [line.rank, line.move, line.evaluationHalfPoints, line.equivalentMoves]),
  [
    [1, "b2", 14, ["b2"]],
    [2, "b1", 4, ["b1", "a2", "c2", "b3"]],
    [3, "a1", -2, ["a1", "c1", "a3", "c3"]],
  ],
);
assert(empty3x3.lines.every((line) => line.exact));
assert.deepEqual(
  [empty3x3.exact, empty3x3.bestMove, empty3x3.evaluationHalfPoints, empty3x3.completedDepth, empty3x3.nodes],
  [true, "b2", 14, 9, 0],
);
// The table reaches the end of the game, so the one report is already the result, and the best
// line scores what it says.
assert.deepEqual(smallestUpdates, [empty3x3]);
assert.equal(new Set(empty3x3.principalVariation).size, 9);
const playedOut3x3 = empty3x3.principalVariation.map(squareOf);
assert.equal(
  2 *
    (scoreOf(playedOut3x3.filter((_, index) => index % 2 === 0)) -
      scoreOf(playedOut3x3.filter((_, index) => index % 2 === 1))),
  empty3x3.evaluationHalfPoints,
);

// The default handicap is the board's 7 points, so that perfect play draws, and the limits are
// accepted and ignored.
const standard3x3 = smallest.analyze({ moves: [], searchTimeMs: 1, maxDepth: 1, boardSize: 3 });
assert.deepEqual(
  [standard3x3.lines.length, standard3x3.bestMove, standard3x3.evaluationHalfPoints, standard3x3.nodes],
  [1, "b2", 0, 0],
);
assert.deepEqual(standard3x3.principalVariation, empty3x3.principalVariation);
assert.deepEqual(
  smallest.analyze({ moves: [], searchTimeMs: 1, boardSize: 3, handicapHalfPoints: defaultHandicapHalfPoints[3] }),
  standard3x3,
);
const lateSmall = smallest.analyze({ moves: ["b2", "a1", "c3", "a3"], searchTimeMs: 1, boardSize: 3, multiPv: 9 });
assert.deepEqual([lateSmall.ok, lateSmall.completedDepth, lateSmall.nodes], [true, 5, 0]);
assert.equal(lateSmall.lines.reduce((count, line) => count + line.equivalentMoves.length, 0), 5);

const fullSmall = ["a1", "b1", "c1", "a2", "b2", "c2", "a3", "b3", "c3"];
for (const [smallRequest, code, message] of [
  [{ moves: ["d1"] }, "malformed_history_move", "history move is not valid a1-c3 notation"],
  [{ moves: [5] }, "malformed_history_move", "each history move must be an a1-c3 string"],
  [{ moves: [...fullSmall, "a1"] }, "invalid_history", "moves cannot contain more than 9 entries"],
  [{ moves: fullSmall }, "terminal_position", "the reconstructed position has no legal move"],
  [{ moves: [], multiPv: 10 }, "invalid_multi_pv", "multiPv must be an integer from 1 through 9"],
  [{ moves: [], handicapHalfPoints: 1001 }, "invalid_handicap",
    "handicapHalfPoints must be an integer from 0 through 1000"],
  [{ moves: ["b2", "b2"] }, "illegal_history_move", "history move is illegal in the reconstructed position"],
]) {
  const refused = smallest.analyze({ searchTimeMs: 1, boardSize: 3, ...smallRequest });
  assert.equal(refused.ok, false);
  assert.equal(refused.error.code, code);
  assert.equal(refused.error.message, message);
}
smallest.reset();
assert.deepEqual(smallest.analyze(smallestRequest), empty3x3);

// One engine may hold both boards, and gives each the answers of an engine holding one.
const both = await createEngine({ wasmUrl: wasmPath, boardSizes: [7, 5, 7], tableUrl: tablePath });
assert.deepEqual(both.info.boardSizes, [5, 7]);
assert.deepEqual(both.analyze(request), first);
assert.deepEqual(
  both.analyze({ moves: [], searchTimeMs: 1, boardSize: 5, multiPv: 25, handicapHalfPoints: 0 }),
  empty5x5,
);
const fileUrlEngine = await createEngine({
  wasmUrl: wasmPath,
  boardSizes: [5],
  tableUrl: pathToFileURL(tablePath),
});
assert.deepEqual(fileUrlEngine.info.boardSizes, [5]);
const everyBoard = await createEngine({ wasmUrl: wasmPath, boardSizes: [7, 3, 5], tableUrl: tablePath });
assert.deepEqual(everyBoard.info.boardSizes, [3, 5, 7]);
assert.deepEqual(everyBoard.analyze(smallestRequest), empty3x3);
assert.deepEqual(
  everyBoard.analyze({ moves: [], searchTimeMs: 1, boardSize: 5, multiPv: 25, handicapHalfPoints: 0 }),
  empty5x5,
);
assert.deepEqual(everyBoard.analyze(request), first);
everyBoard.dispose();

for (const boardSizes of [[], [4], [6], [3, 4], [5, 6], "5", 5, null]) {
  await assert.rejects(createEngine({ wasmUrl: wasmPath, boardSizes }), TypeError);
}
const table = new Uint8Array(await readFile(tablePath));
const tableUrlOf = (bytes) =>
  `data:application/octet-stream;base64,${Buffer.from(bytes).toString("base64")}`;
const otherBoard = Uint8Array.from(table);
otherBoard[8] = 4;
const damagedTable = Uint8Array.from(table);
damagedTable[1000] ^= 1;
for (const [tableUrl, code, reason] of [
  [`${tablePath}.missing`, "table_unavailable", undefined],
  [tableUrlOf(Uint8Array.of(1, 2, 3)), "invalid_table", "not a table file"],
  [tableUrlOf(otherBoard), "invalid_table", "table is for a 4x4 board"],
  [tableUrlOf(damagedTable), "invalid_table", "table file is damaged"],
  [tableUrlOf(table.subarray(0, table.length - 1000)), "invalid_table", "table file is damaged"],
]) {
  await assert.rejects(createEngine({ wasmUrl: wasmPath, boardSizes: [5], tableUrl }), (error) => {
    assert(error instanceof TableLoadError);
    assert.equal(error.code, code);
    if (reason !== undefined) {
      assert.equal(error.reason, reason);
      assert.equal(error.message, `could not load the 5x5 table: ${reason}`);
    }
    return true;
  });
}
// A table is not downloaded for an engine that does not ask for the 5x5 board.
const withoutTable = await createEngine({ wasmUrl: wasmPath, tableUrl: `${tablePath}.missing` });
assert.deepEqual(withoutTable.info.boardSizes, [7]);

// Threads. Node has the shared memory and Workers they need.
const { threadSupport } = await import(pathToFileURL(loaderPath).href);
const packageDirectory = dirname(wasmPath);
for (const file of ["poe2-engine.mjs", "poe2-engine.wasm"]) {
  assert(packageMetadata.files.includes(file));
  assert.equal(packageMetadata.exports[`./${file}`], `./${file}`);
}
assert.deepEqual(
  packageMetadata.files.filter((file) => file.startsWith("poe2-engine")),
  ["poe2-engine.mjs", "poe2-engine.wasm"],
);
const support = threadSupport();
assert(Object.isFrozen(support));
if (navigator.hardwareConcurrency < 2) {
  assert.equal(support.code, "one_processor");
} else {
  assert.deepEqual(support, { maxThreads: Math.min(navigator.hardwareConcurrency, 256) });
}
assert.equal(engine.info.threads, 1);
assert.equal(engine.info.maxThreads, support.maxThreads);
for (const threads of [0, -1, 1.5, "2", null, Number.NaN, Infinity]) {
  await assert.rejects(createEngine({ wasmUrl: wasmPath, threads }), TypeError);
}
// Threads search only the 7x7 board, so a 5x5 engine does not load them.
assert.equal((await createEngine({ boardSizes: [5], threads: 4 })).info.threads, 1);

if (support.maxThreads > 1) {
  const threads = Math.min(4, support.maxThreads);
  const threaded = await createEngine({ threads });
  assert.deepEqual(threaded.info, { ...engine.info, threads });
  assert.equal((await createEngine({ threads: 10 ** 6 })).info.threads, support.maxThreads);

  const nodeLimitedThreads = await createEngine({ threads });
  assert.deepEqual(nodeLimitedThreads.analyze(nodeLimited), nodeLimitedResult);
  nodeLimitedThreads.dispose();

  // An exact result is the result of perfect play however many threads found it.
  const threadedTimed = threaded.analyze({ moves: moves.slice(0, 41), searchTimeMs: 60000, multiPv: 2 });
  assert.equal(threadedTimed.exact, true);
  assert.deepEqual(
    threadedTimed.lines.map((line) => [line.evaluationHalfPoints, line.exact]),
    timedResult.lines.map((line) => [line.evaluationHalfPoints, line.exact]),
  );

  // Each analysis starts its helpers and joins them before it returns, so analyses can follow one
  // another without returning to the event loop.
  for (let index = 0; index < 30; index += 1) {
    const result = threaded.analyze(index % 2 === 0 ? request : { moves: [], searchTimeMs: 20 });
    assert.equal(result.ok, true);
    if (index % 2 === 0) {
      assert.equal(result.evaluationHalfPoints, first.evaluationHalfPoints);
      assert.equal(result.exact, true);
    }
  }

  // The helpers of a running analysis hold the pool's Workers, so it cannot start another; an
  // engine on one thread still can, as before.
  const nestedIn = (outer) => {
    let nested;
    outer.analyze({ moves: [], searchTimeMs: 5000, maxDepth: 3 }, {
      onProgress() {
        nested ??= outer.analyze(request);
      },
    });
    return nested;
  };
  assert.deepEqual(nestedIn(threaded), {
    ok: false,
    error: {
      code: "invalid_request",
      message: "an engine with threads analyzes one position at a time, so analyze cannot be called from onProgress",
      field: "request",
    },
    engineVersion,
    apiVersion: 1,
  });
  assert.equal(threaded.analyze(request).ok, true);
  assert.equal(nestedIn(await createEngine()).ok, true);

  // A table of 2048 MiB fits beside both boards on the most threads, and the file's URLs can be
  // given.
  const largest = await createEngine({
    threads: support.maxThreads,
    hashMb: 2048,
    boardSizes: [5, 7],
    scriptUrl: pathToFileURL(`${packageDirectory}/poe2-engine.mjs`),
    wasmUrl: `${packageDirectory}/poe2-engine.wasm`,
  });
  assert.deepEqual([largest.info.hashMb, largest.info.threads], [2048, support.maxThreads]);
  assert.equal(largest.analyze(request).evaluationHalfPoints, first.evaluationHalfPoints);
  assert.equal(largest.analyze({ ...openingRequest, maxDepth: 6 }).completedDepth, 6);
  largest.dispose();

  assert.deepEqual(withLimitedMemory(threads), withLimitedMemory(1));

  // An engine with threads can be reset between analyses, and disposed; disposing ends its Workers,
  // so Node can exit at once.
  threaded.reset();
  assert.equal(threaded.analyze(request).evaluationHalfPoints, first.evaluationHalfPoints);
  threaded.dispose();
  assert.equal(threaded.analyze(request).error.message, "this engine was disposed");
  const disposedEngine = `(async () => {
    const [loaderUrl, threads] = process.argv.slice(1);
    const { default: createEngine } = await import(loaderUrl);
    const engine = await createEngine({ threads: Number(threads) });
    const result = engine.analyze({ moves: ["d4", "c3"], searchTimeMs: 200 });
    engine.dispose();
    console.log(JSON.stringify({ ok: result.ok, threads: engine.info.threads }));
  })()`;
  const started = performance.now();
  assert.deepEqual(
    JSON.parse(execFileSync(process.execPath, ["-e", disposedEngine, pathToFileURL(loaderPath).href,
      String(threads)], { encoding: "utf8", timeout: 20000 })),
    { ok: true, threads },
  );
  assert(performance.now() - started < 10000, "Node waits for nothing after dispose()");
}

// Only the Workers of the threads load the engine's script from its URL, so an engine with one
// thread never needs it there.
const withoutScript = await createEngine({ scriptUrl: `${packageDirectory}/poe2-engine.missing.mjs` });
assert.equal(withoutScript.analyze({ moves: ["d4", "c3"], maxDepth: 3, searchTimeMs: 60000 }).ok, true);
withoutScript.dispose();

// The engine's memory cannot grow, so the heaviest kind of request runs on an engine of the default
// options: five lines searched to the end of the game.
const heaviest = await createEngine();
const lateGame = ["d4", "d3", "d5", "c4", "e5", "c3", "c5", "e3", "b5", "f5", "f3", "e4", "c2", "b3",
  "d6", "b4", "f4", "e2", "a5", "a3", "e6", "f6", "d2", "b2", "b6", "c6", "f2", "f1", "c7", "g3", "d7",
  "e7"];
const toTheEnd = heaviest.analyze({ moves: lateGame, multiPv: 5, maxDepth: 49, searchTimeMs: 600000 });
assert.deepEqual([toTheEnd.ok, toTheEnd.exact, toTheEnd.lines.length], [true, true, 5]);
heaviest.dispose();

// The memory is shared, and is made as large as the options need and no larger: the tables, 16 MiB
// for the rest, the 3x3 board included, 32 MiB more with the 5x5 board, and 2 MiB for each helper
// thread.
const Memory = WebAssembly.Memory;
const madeMemories = [];
let refuseMemoryAbove = Infinity;
let sharedMemory = true;
WebAssembly.Memory = class extends Memory {
  constructor(descriptor) {
    if (descriptor.maximum > refuseMemoryAbove) {
      throw new RangeError("WebAssembly.Memory(): could not allocate memory");
    }
    super({ ...descriptor, shared: descriptor.shared && sharedMemory });
    madeMemories.push(descriptor);
  }
};
try {
  const pages = (mebibytes) => mebibytes * 16;
  const madeFor = async (options) => {
    madeMemories.length = 0;
    const made = await createEngine(options);
    made.dispose();
    return madeMemories.filter((descriptor) => descriptor.maximum > 1);
  };
  const memoryOf = (mebibytes) => [{ initial: pages(mebibytes), maximum: pages(mebibytes), shared: true }];
  assert.deepEqual(await madeFor({}), memoryOf(16 + 64));
  assert.deepEqual(await madeFor({ hashMb: 40 }), memoryOf(16 + 32));
  assert.deepEqual(await madeFor({ hashMb: 1 }), memoryOf(16 + 1));
  assert.deepEqual(await madeFor({ boardSizes: [5] }), memoryOf(16 + 32 + 32));
  assert.deepEqual(await madeFor({ boardSizes: [3] }), memoryOf(16));
  assert.deepEqual(await madeFor({ boardSizes: [3, 7] }), memoryOf(16 + 64));
  if (support.maxThreads >= 4) {
    assert.deepEqual(await madeFor({ threads: 4, hashMb: 2048, boardSizes: [5, 7] }),
      memoryOf(16 + 2048 + 32 + 32 + 3 * 2));
  }

  // A browser that does not give the memory refuses the engine before anything is downloaded.
  refuseMemoryAbove = pages(200);
  await assert.rejects(
    createEngine({ hashMb: 256, boardSizes: [5, 7], tableUrl: `${tablePath}.missing` }),
    (error) => {
      assert(error instanceof EngineLoadError);
      assert.equal(error.code, "out_of_memory");
      assert.equal(error.reason, "the engine's tables need 288 MiB, more memory than it could get");
      return true;
    },
  );
  assert.equal((await createEngine({ hashMb: 128 })).info.hashMb, 128);

  // Without a shared memory, as in a WebAssembly without threads, there is no engine.
  refuseMemoryAbove = Infinity;
  sharedMemory = false;
  await assert.rejects(createEngine(), (error) => {
    assert(error instanceof EngineLoadError);
    assert.equal(error.code, "unsupported_browser");
    assert.equal(error.reason, "this browser's WebAssembly cannot make a shared memory, which the engine runs in");
    return true;
  });
} finally {
  WebAssembly.Memory = Memory;
}

// reset() returns an engine to what a new one answers, position counts and reports included, on
// both boards; dispose() frees it. Called from onProgress, both wait until analyze returns.
const resetRequest = { moves: ["d4", "c3", "e5"], searchTimeMs: 600000, maxDepth: 6, multiPv: 2 };
const withReports = (subject, analysisRequest) => {
  const reports = [];
  const result = subject.analyze(analysisRequest, { onProgress: (update) => reports.push(update) });
  return { result, reports };
};
const newAnswer = withReports(await createEngine(), resetRequest);
const reusedEngine = await createEngine();
for (const moves of [["a1", "g7", "b2"], ["d4", "c3"], resetRequest.moves]) {
  reusedEngine.analyze({ ...resetRequest, moves });
}
assert(reusedEngine.analyze(resetRequest).nodes < newAnswer.result.nodes);
reusedEngine.reset();
assert.deepEqual(withReports(reusedEngine, resetRequest), newAnswer);
let resetInProgress = false;
reusedEngine.analyze({ ...openingRequest, maxDepth: 3 }, {
  onProgress() {
    reusedEngine.reset();
    resetInProgress = true;
  },
});
assert(resetInProgress);
assert.deepEqual(withReports(reusedEngine, resetRequest), newAnswer);

const solvedRequest = { moves: tenStones, searchTimeMs: 1, boardSize: 5, multiPv: 25 };
const solvedNew = await createEngine({ boardSizes: [5, 7], tableUrl: tablePath });
const solvedAnswer = withReports(solvedNew, solvedRequest);
assert.notEqual(solvedNew.analyze(solvedRequest).nodes, solvedAnswer.result.nodes);
solvedNew.analyze(resetRequest);
solvedNew.reset();
assert.deepEqual(withReports(solvedNew, solvedRequest), solvedAnswer);
assert.deepEqual(withReports(solvedNew, resetRequest), newAnswer);

const disposedEarly = await createEngine();
const lastAnswer = disposedEarly.analyze(resetRequest, {
  onProgress() {
    disposedEarly.dispose();
  },
});
assert.deepEqual(lastAnswer, newAnswer.result);
assert.deepEqual(disposedEarly.analyze(request), {
  ok: false,
  error: { code: "invalid_request", message: "this engine was disposed" },
  engineVersion,
  apiVersion: 1,
});
assert.throws(() => disposedEarly.reset(), { message: "reset was called on an engine that was disposed" });
disposedEarly.dispose();
assert.equal(disposedEarly.info.threads, 1);

// stopSignal is one 32-bit integer in the engine's shared memory. A 7x7 analysis with a stopId runs
// while it holds that value, and once another thread changes it, stops as when its time runs out
// and leaves the engine as it would.
{
  const stoppable = await createEngine({ wasmUrl: wasmPath });
  const { stopSignal } = stoppable;
  assert(stopSignal instanceof Int32Array);
  assert.equal(stopSignal.length, 1);
  assert.equal(Object.prototype.toString.call(stopSignal.buffer), "[object SharedArrayBuffer]");
  assert.equal(Atomics.load(stopSignal, 0), 0);
  for (const stopId of [1.5, "1", 2 ** 31, -(2 ** 31) - 1, null, Number.NaN]) {
    const refused = stoppable.analyze({ moves: [], searchTimeMs: 10, stopId });
    assert.deepEqual(refused.error, {
      code: "invalid_stop_id",
      message: "stopId must be an integer from -2147483648 through 2147483647",
      field: "stopId",
    });
  }

  Atomics.store(stopSignal, 0, -7);
  assert.deepEqual(stoppable.analyze({ ...nodeLimited, stopId: -7 }), nodeLimitedResult);
  const unstarted = stoppable.analyze({ moves: [], searchTimeMs: 600000, stopId: 8 });
  assert.equal(unstarted.error.code, "search_incomplete");
  assert.equal(unstarted.error.message, "the analysis was stopped before depth 1 completed");

  // The thread that analyzes can stop itself too, from onProgress, where no page is isolated.
  let reports = 0;
  const selfStart = performance.now();
  const selfStopped = stoppable.analyze(
    { moves: ["d4", "a1", "c4"], searchTimeMs: 600000, stopId: -7 },
    {
      onProgress() {
        reports += 1;
        Atomics.store(stopSignal, 0, -8);
      },
    },
  );
  assert(performance.now() - selfStart < 5000);
  assert.deepEqual([selfStopped.ok, selfStopped.completedDepth], [true, reports]);
  stoppable.dispose();

  const { Worker } = await import("node:worker_threads");
  const stopAfter = (signal, milliseconds) =>
    new Worker(
      `const { workerData } = require("node:worker_threads");
       setTimeout(() => Atomics.store(workerData.signal, 0, 2), workerData.milliseconds);`,
      { eval: true, workerData: { signal, milliseconds } },
    );
  for (const options of [{}, { threads: 4 }, { search: "mcts" }, { search: "mcts", threads: 4 }]) {
    const subject = await createEngine({ wasmUrl: wasmPath, ...options });
    Atomics.store(subject.stopSignal, 0, 1);
    const stopper = stopAfter(subject.stopSignal, 300);
    const start = performance.now();
    const stopped = subject.analyze({ moves: ["d4", "a1", "c4"], searchTimeMs: 600000, multiPv: 2, stopId: 1 });
    const elapsed = performance.now() - start;
    await stopper.terminate();
    assert.equal(stopped.ok, true, JSON.stringify(options));
    assert(elapsed >= 250 && elapsed < 5000, `${JSON.stringify(options)} stopped after ${elapsed} ms`);
    assert(stopped.completedDepth >= 1);
    assert.equal(stopped.lines.length, 2);
    const next = subject.analyze({ moves: ["d4", "a1", "c4"], maxNodes: 20000, stopId: 2 });
    assert.equal(next.ok, true);
    assert(next.nodes >= 20000);
    subject.dispose();
  }
}

// Where WebAssembly has no vector instructions, as in a browser older than the engine file needs,
// createEngine says so before it reads the engine file or the table.
const validate = WebAssembly.validate;
const probes = [];
WebAssembly.validate = (bytes) => {
  probes.push(Uint8Array.from(bytes));
  return false;
};
try {
  for (const options of [
    {},
    { wasmUrl: `${wasmPath}.missing` },
    { wasmUrl: `${wasmPath}.missing`, boardSizes: [5], tableUrl: `${tablePath}.missing` },
  ]) {
    await assert.rejects(createEngine(options), (error) => {
      assert(error instanceof EngineLoadError);
      assert.equal(error.name, "EngineLoadError");
      assert.equal(error.code, "unsupported_browser");
      assert.match(error.reason, /128-bit vector instructions/);
      assert.equal(error.message, `could not load the engine: ${error.reason}`);
      return true;
    });
  }
  // A wrong option is the caller's mistake in every browser.
  await assert.rejects(createEngine({ boardSizes: [] }), TypeError);
} finally {
  WebAssembly.validate = validate;
}
// What createEngine asks about is a module this WebAssembly accepts, or no engine above loaded.
assert.equal(probes.length, 3);
assert(probes.every((probe) => validate(probe)));
