# @poe2/engine-wasm

Browser WebAssembly package for the PoE2 engine: the 7x7 board by search (minimax, or MCTS on request), and the 3x3 and 5x5 boards solved.

## Use

Call the synchronous analyzer from a module Worker and reuse one engine between searches. To end a 7x7 search early, stop it through `engine.stopSignal` (below), which keeps the engine and what it has searched.

```ts
import createEngine from "@poe2/engine-wasm";
import wasmUrl from "@poe2/engine-wasm/poe2-engine.wasm?url";

const engine = await createEngine({ wasmUrl });
const result = engine.analyze(
  {
    moves: ["d4", "a1"],
    searchTimeMs: 1_000,
    multiPv: 3,
  },
  {
    onProgress(update) {
      self.postMessage({ type: "progress", update });
    },
  },
);
```

`moves` is a legal history in `a1`–`g7` notation, `searchTimeMs` is a positive integer, required unless the request has `maxNodes`, `multiPv` accepts 1–5, or 1–49 from an engine created with `search: "mcts"`, and defaults to 1 (asking for more lines than the position has groups of moves returns them all, and MCTS lists only the moves it visited), and `maxDepth` accepts 1–49 for bounded tests.

`maxNodes`, an integer from 1 through `Number.MAX_SAFE_INTEGER`, stops the 7x7 search after that many positions. Such a search runs on one thread, so a new engine returns the same result for it every time and on any device: the limit for an opponent of fixed strength. Its time grows with `maxNodes`, about 0.2 s a million positions on one thread of a desktop browser, so it needs no `searchTimeMs`; given both, the first of `searchTimeMs`, `maxDepth`, and `maxNodes` reached stops the search.

Successful responses contain ranked `lines`, `completedDepth`, cumulative `nodes`, and `exact`; failures contain a structured `error`. `lines` remains in engine preference order, so do not re-sort it numerically.

`stopId`, a 32-bit integer, lets another thread stop a 7x7 analysis: it searches while `engine.stopSignal[0]`, one integer in the engine's shared memory, holds that value, and once the integer changes, it stops as when its time runs out and returns what it has. The Worker posts `engine.stopSignal` to the page once, which needs a cross-origin isolated page, as threads do; the page stores a new value with `Atomics.store` before each request, sends it as the request's `stopId`, and stores another to stop. A stop takes effect within a millisecond, or once MCTS has finished pruning a full tree. A request without `stopId` searches as before. See `docs/wasm.md` in the repository for an example.

An engine keeps what it has searched for the requests that follow, so a later position of the same game is searched sooner. `engine.reset()` forgets it: the next request returns exactly what it would on a new engine. `engine.dispose()` frees the engine's memory and ends its threads' Workers; afterwards `analyze` returns `invalid_request` and `reset` throws. To change `threads` or `hashMb`, dispose of the engine and create another.

`evaluationHalfPoints` is twice Player 1's final points minus Player 2's, less the handicap: positive favors Player 1, and 0 is a draw. `handicapHalfPoints` (0–1000) shifts every evaluation and changes no move. With MCTS's net `evaluationHalfPoints` is `null` (see MCTS). Its default depends on the board and is exported as `defaultHandicapHalfPoints`, `{ 3: 14, 5: 16, 7: 14 }`: the game's 7 points on 7x7, the best estimate of its value, and on a solved board its value under perfect play, so that perfect play draws. 7x7's was 11, 5.5 points, through 0.17, and 5x5's through 0.10.0. `exact` is true when an evaluation is the result of perfect play and false when it is the engine's estimate: always true on 3x3 and 5x5, and true on 7x7 when the search reached the end of the game with every move searched in full.

## Browser support

The engine uses WebAssembly's 128-bit vector instructions and a shared memory, which browsers have from Chrome 91, Firefox 89, and Safari 16.4 (Node from 16.4), on any page, except that Chrome on Android makes the shared memory from 92 on a page without the cross-origin isolation headers of [threads](#threads) (from 91 on a page with them; this is from Chromium's source, not tested). In an older browser `createEngine` downloads nothing and rejects with an `EngineLoadError` whose `code` is `"unsupported_browser"`:

```ts
import createEngine, { EngineLoadError } from "@poe2/engine-wasm";

const engine = await createEngine({ wasmUrl }).catch((error) => {
  if (error instanceof EngineLoadError) {
    // Tell the visitor that their browser is too old for the engine.
  }
  throw error;
});
```

## Table size

The 7x7 search keeps what it has searched in a table of 64 MiB, the native engine's size, which the engine holds for as long as it lives. `hashMb`, an integer from 1 through 2048, sets the most memory the table may take; it takes the largest power of two not above it, and `engine.info.hashMb` reports the size it has (0 for an engine without the 7x7 board):

```ts
const engine = await createEngine({ wasmUrl, hashMb: 256 });
console.log(engine.info.hashMb); // 256
```

The engine's memory is made once, as large as its options need: the tables, 16 MiB for the rest (the 3x3 board included), 32 MiB more with the 5x5 board, and 2 MiB for each thread after the first. When the browser does not give it, `createEngine` rejects, before it downloads anything, with an `EngineLoadError` whose `code` is `"out_of_memory"`; a `hashMb` that is not an integer from 1 through 2048 is a `TypeError`. The 5x5 board's search takes 32 MiB whatever `hashMb` is.

Through 0.8.0 the table was 16 MiB. With `hashMb: 16` a new engine on one thread returns exactly what 0.8.0 returned; with the default it can return other `nodes`, and in a timed search another depth, move, or evaluation.

## Threads

`threads`, an integer from 1 (the default), has that many threads search each 7x7 position together. They share the table, and an exact result is the same on any number of them; other results can differ from run to run. `threadSupport()` says, without downloading anything, how many an engine can have: `{ maxThreads }`, the logical processors the browser reports up to 256, or `{ maxThreads: 1, code, reason }` where threads cannot work. Asking for more gives `maxThreads`, so a site can ask without checking; `engine.info.threads` reports what the engine has, and `threads` that is not an integer from 1 is a `TypeError`. Each thread after the first is a Worker. Firefox lets a site have 512 Workers and holds back the rest, and up to Firefox 153 a held-back Worker freezes the thread that created it when it starts, so in Firefox keep a site's engines under 512 threads in all.

```ts
import createEngine, { threadSupport } from "@poe2/engine-wasm";
import wasmUrl from "@poe2/engine-wasm/poe2-engine.wasm?url";
import scriptUrl from "@poe2/engine-wasm/poe2-engine.mjs?url";

console.log(threadSupport()); // { maxThreads: 8 }, or { maxThreads: 1, code: "not_cross_origin_isolated", reason: "…" }
const engine = await createEngine({ wasmUrl, scriptUrl, threads: 4 });
console.log(engine.info.threads); // 4
```

The engine is one file, `poe2-engine.mjs` with `poe2-engine.wasm`. With one thread it starts no Worker and runs on any page. With more, each thread after the first is a Worker running `poe2-engine.mjs`, which needs a cross-origin isolated page; `scriptUrl` names that file where the package's own URL does not, and an engine with one thread never requests it. Send these headers on every response of the site, `304 Not Modified` included:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

- The site's own Worker script and `poe2-engine.mjs` need `Cross-Origin-Embedder-Policy` too, and the script must come from the page's origin. When the browser refuses the engine's Workers, `createEngine` rejects with an `EngineLoadError` whose `code` is `"threads_failed"`; an engine with one thread can still be created. Firefox before 114 has no module Workers, which the threads are, so expect `threads_failed` there on an isolated page (not tested). Safari refuses them when a `304 Not Modified` response lacks the header, even if the cached response had it.
- `Cross-Origin-Embedder-Policy: credentialless` isolates the page in Chrome and Firefox but not in Safari.
- Under these headers the page loads images, scripts, and frames from other origins only when they send `Cross-Origin-Resource-Policy` or are requested with CORS, and it cannot reach windows of other origins it opens (sign-in and payment pop-ups).
- Call `analyze` from a module Worker. The threads start with each search and end before `analyze` returns, so it can be called many times in a row. `engine.dispose()` ends the engine's Workers; terminating the Worker that created the engine does too, and is how to stop a search.
- An engine with more than one thread analyzes one position at a time: `analyze` called from `onProgress` returns `invalid_request`.
- In Vite, name the files with `?url` imports as above, and set the headers in a plugin's `configureServer` and `configurePreviewServer` middleware: `server.headers` and `preview.headers` leave them off 304 responses, and Safari then refuses the threads of a second engine (`docs/wasm.md`, Bundlers, has the configuration).

## The 3x3 and 5x5 boards

The 3x3 and 5x5 boards are solved: every evaluation on them is exact. An engine analyzes the board sizes it was created with, `[7]` by default (`supportedBoardSizes` is `[3, 5, 7]`):

```ts
import createEngine, { supportedBoardSizes } from "@poe2/engine-wasm";
import wasmUrl from "@poe2/engine-wasm/poe2-engine.wasm?url";
import tableUrl from "@poe2/engine-wasm/poe2-table-5x5.bin?url";

const engine = await createEngine({ wasmUrl, tableUrl, boardSizes: [3, 5] });
const result = engine.analyze({ moves: ["c3", "b2"], searchTimeMs: 1, boardSize: 5, multiPv: 25 });
```

On both boards `searchTimeMs`, `maxDepth`, and `maxNodes` are checked and then ignored, and `onProgress` is called once, as soon as every evaluation is known: `analyze` then only carries the first line on to the end of the game. `engine.info.boardSizes` lists what the engine holds.

- **3x3**: the table of the whole game is in the engine file, so 3 in `boardSizes` downloads nothing more. `moves` is in `a1`–`c3` notation and `multiPv` accepts 1–9. Nothing is searched (`nodes` is 0), and every line already reaches the end of the game.
- **5x5**: with 5 in `boardSizes`, `createEngine` downloads the 2.7 MB table and unpacks it before it resolves. `moves` is in `a1`–`e5` notation and `multiPv` accepts 1–25. An analysis cannot be interrupted, and a new engine unpacks the table again, so let a running 5x5 analysis finish instead of terminating its Worker.

## Nets

The engine analyzes with its built-in net unless it is given the bytes of a net file:

```ts
const net = await (await fetch(netUrl)).arrayBuffer();
const engine = await createEngine({ wasmUrl, net });
console.log(engine.info.net); // { name: "run1/g000", id: "633309adb322", sha256: "…", design: "pattern-gain-v1" }
```

`net` accepts an `ArrayBuffer` or any view of one, such as a `Uint8Array`. The engine checks the file exactly as the native engine's `--net` does. When it cannot use the file, `createEngine` rejects with a `NetLoadError` whose `code` is `"invalid_net"` and whose `reason` says why, for example `net file is damaged: its integrity check does not match its contents` or `net design "pattern-gain-v9" is not supported by this engine (supported: pattern-gain-v1, pattern-gain-v2, pattern-gain-v3, pattern-gain-v4)`; it rejects with a `TypeError` when `net` is not binary data. `engine.info` reports `engineVersion`, `apiVersion`, the net `designs` the engine supports, the `net` it analyzes with, its `boardSizes`, its table's `hashMb`, its `threads`, `maxThreads`, its 7x7 `search`, and that search's `evaluator`; for an MCTS engine `designs` and `net` are MCTS's.

The package ships the minimax nets a site may offer as `nets/<run>-<generation>.poe2net` and lists them in `nets`, strongest first: each won its gate against the next.

```ts
import createEngine, { nets } from "@poe2/engine-wasm";
import netUrl from "@poe2/engine-wasm/nets/run1-g002.poe2net?url";

const chosen = nets.find((net) => net.name === "run1/g002");
const engine = await createEngine({ wasmUrl, net: await (await fetch(netUrl)).arrayBuffer() });
console.log(engine.info.net.sha256 === chosen.sha256); // true
```

They are `run4/g000` (built in, `pattern-gain-v4`), `run3/g000` (`pattern-gain-v3`), `run2/g000` (`pattern-gain-v2`), `run1/g002`, `run1/g001`, and `run1/g000` (`pattern-gain-v1`). An entry gives the net's `name`, `id`, and `sha256` as `engine.info.net` reports them once it is loaded, its `design`, its `file`, whether it is `builtIn`, and the `gate` it won: its `scorePercent` against `against` over `games` games at 100 ms a move from the opening book `book`. Scores from different books cannot be compared. The `id` of `run1/g000` and `run1/g001` is not the start of their `sha256`, so compare a loaded net by `sha256`. Each net searches exactly as the native engine does with `--net` and the same file.

Minimax can also judge positions without a net, as the v0.1 engine did: `createEngine({ evaluator: "two-ply-closure" })` scores the exact result of the next two placements by the board alone, as the native engine's `--evaluator two-ply-closure` does. `run1/g000`, the first net, scored 91.7% against the v0.1 engine, and each later net beat the one before it. `evaluator` is `"pattern-gain"` (the default, with the net) or `"two-ply-closure"`, listed in `supportedEvaluators`; anything else is a `TypeError`, as are `net` given with `"two-ply-closure"` and MCTS's evaluators. `engine.info.evaluator` reports it.

## MCTS

`createEngine({ search: "mcts" })` searches the 7x7 board by Monte Carlo tree search instead of minimax, as the native `poe2_mcts` does by default: PUCT on a graph of exact positions guided by MCTS's own net, `mcts12/g000` unless `net` gives another MCTS net, playing for the win. `search` is `"minimax"` (the default) or `"mcts"`, listed in `supportedSearches`; anything else is a `TypeError`. `engine.info.search` reports it. With MCTS, `evaluator` is `"policy-value"` (the default, with the net) or `"random-playouts"`, UCB1 judging positions by random playouts, which reads no net and searches as `search: "mcts"` did through 0.16.0; they are listed in `supportedMctsEvaluators`, and anything else is a `TypeError`. Natively the graph search with `mcts4/g000` scored 58.2% against 0.20.0's tree search in its gate on `holdout-v3` at 7 points (194 games) and 62.5% against minimax with its built-in net on `development-v3` (200 games), at 100 ms a move. Requests are the same as for minimax, and:

- `nodes` and `maxNodes` count the root's visits. An analysis continues the previous analysis's graph (or tree, with random playouts) when its position is that one's or follows it, and the visits it reuses count; `reset()` starts a new one. With `maxNodes` on one thread the same analyses from a new engine or after `reset()` return the same results on every device; with the net, a continued analysis keeps visits gathered through other lines to its positions and does not return what a new search returns at the same `maxNodes`.
- `lines` start with `bestMove`, then list the other moves by visits. With the net, the engine chooses the visited move with the highest `Q - 1 / sqrt(visits)`, where `Q` is the mover's mean result (`winRate` for Player 1, `1 - winRate` for Player 2). Ties favor more visits, then the lower square index. Random playouts choose by visits. Each line adds `visits`, `winRate`, Player 1's chance of winning after the handicap as the simulations through the move found it (a draw counts half), and `drawRate`, the share of them that finished in a draw (only an even `handicapHalfPoints` allows draws, and the net predicts none). Player 1 wins `winRate - drawRate / 2` and loses `1 - winRate - drawRate / 2`.
- `evaluationHalfPoints` is `null` with the net, which gives chances of winning, not margins: `winRate` is the evaluation. With random playouts it is Player 1's mean final margin of the simulations, which play random moves, so it is a rough guide, not a judgment of best play.
- The built-in net learned from games whose handicaps were drawn from 4 to 10 points, so its win rates follow the handicap from the first move; far outside that range they are rough. `mcts2/g000`, the built-in net through 0.18.0, learned from games with 5.5 points, and its win rates early in a game move too little with the handicap.
- Each line's `principalVariation` follows the most visited reply from each position after its move. `completedDepth` is the simulations' average depth in the tree, rounded down to two decimals (3.24, say; through 0.18.0 its whole part), and `selectiveDepth` their deepest (Lc0's depth and seldepth). `exact` is always false. `maxDepth` stops the search once `completedDepth` reaches it, as Lc0's `go depth` does.
- `onProgress` is called whenever another move becomes the most visited, at least every 500 ms, and last with the result; each report is the full result of the search so far. Reporting changes no result.
- It searches on the engine's `threads`, which share one tree; with more than one, a `maxNodes` result can change from one run to the next. `hashMb` (64 by default) is its tree's memory.

The package ships MCTS's nets as `nets/<run>-<generation>.poe2net` and lists them in `mctsNets`, strongest first, with entries shaped as those of `nets`. `net` with `search: "mcts"` must be an MCTS net, and a minimax net there is a `NetLoadError`, as is an MCTS net for minimax.

Build and installation instructions are in `docs/wasm.md` in the source repository.
