# Browser WebAssembly Engine

## Toolchain

The `wasm-release` preset requires the Emscripten version pinned in [`.emscripten-version`](../.emscripten-version):

```bash
git clone https://github.com/emscripten-core/emsdk.git
cd emsdk
POE2_EMSDK_VERSION="$(sed -n '1p' /path/to/PoE2-engine/.emscripten-version)"
./emsdk install "${POE2_EMSDK_VERSION}"
./emsdk activate "${POE2_EMSDK_VERSION}"
source ./emsdk_env.sh
```

Source `emsdk_env.sh` in every shell that configures or builds the preset.

## Build and Install

For a local development build with an installed SDK:

```bash
cd /path/to/PoE2-engine
cmake --preset wasm-release
cmake --build --preset wasm-release
ctest --preset wasm-release
```

The generated npm package is `build/wasm-release/package`; install it from the frontend with:

```bash
npm install /path/to/PoE2-engine/build/wasm-release/package
```

For the reproducible release package, Docker supplies the pinned SDK and Node.js:

```bash
make release-package
```

This runs the WebAssembly smoke test and writes the npm tarball and its checksum under `build/dist/v<version>/`. It does not publish an image or package. See [Releasing](releasing.md) for the full release checklist.

## Use

`analyze()` is synchronous, so call it from a module Worker and reuse the engine between searches. To end a 7x7 search early, [stop it](#stopping-an-analysis) through `engine.stopSignal`, which keeps the engine and what it has searched.

```ts
import createEngine from "@poe2/engine-wasm";
import wasmUrl from "@poe2/engine-wasm/poe2-engine.wasm?url";

const engine = await createEngine({ wasmUrl });
const result = engine.analyze(
  {
    moves: ["d4", "a1", "c4"],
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

The 7x7 board is searched by minimax unless the engine is created with `search: "mcts"`, which searches it by [MCTS](#mcts) instead; a request is the same for both.

`maxNodes`, an integer from 1 through `Number.MAX_SAFE_INTEGER`, stops the 7x7 search after that many positions, and the result is the deepest depth it completed, as when time runs out. A search with it runs on one thread whatever the engine's `threads`, so a new engine, or one after `reset()`, returns the same result for it every time and on any device, as the native engine's `go nodes` does. That makes it the limit for an opponent of fixed strength; a search with a time limit goes deeper on a faster device. With `maxNodes` a request may leave out `searchTimeMs`, and the search then stops at `maxNodes` or `maxDepth` alone. Its time grows with `maxNodes`, not with the depth it reaches: each depth takes several times the positions of the one before, but the search stops in the middle of a depth when they run out and returns the last depth it completed, so a million positions take about 0.2 s on one thread of a desktop browser. With both, the first limit reached stops the search, and the time limit is also the most a slow device will think. Through 0.12.0 `searchTimeMs` was required with `maxNodes` too. A limit too small to complete depth 1 returns `search_incomplete`.

Successful responses contain `lines`, `completedDepth`, cumulative `nodes`, and `exact`; failures contain a structured `error`. `lines` remains in engine preference order, so do not re-sort it numerically. A line is one group of moves that turn or mirror into each other in the position, all listed in `equivalentMoves`.

Minimax uses the same [move order](api.md#minimax-command-line) with all limits.
With `searchTimeMs`, `maxNodes` or both it tries up to four replies one ply from
the leaves and eight two plies from them, always keeping every root choice.
Adding `maxDepth` disables these limits and late move reductions.

`onProgress` is called after each completed depth. With only a clock, minimax
tries its last depth twice and reports an estimate followed by the exact result
if both passes finish. With `maxNodes` or `maxDepth` the last depth goes straight
to the full search. Only the full search can report `exact: true`.

An engine keeps what it has searched for the requests that follow, so a later position of the same game is searched sooner, and a request can return other moves, evaluations, or `nodes` than it would on a new engine. `engine.reset()` forgets it: the next request returns exactly what it returns on a new engine with the same options, `nodes` and progress reports included, on both boards. `engine.dispose()` frees the engine's memory and ends the Workers of its [threads](#threads); afterwards `analyze` returns the error `invalid_request` with the message `this engine was disposed`, `reset` throws, and `dispose` does nothing. Called from `onProgress`, `reset` and `dispose` wait until `analyze` returns, since an exception thrown through the search would leave it running. The threads and the table size are fixed when an engine is created: to change them, dispose of the engine and create another.

## Stopping an analysis

While `analyze` runs, its Worker receives no message. Since 0.14.0 another thread can still stop a 7x7 analysis through `engine.stopSignal`, one 32-bit integer in the engine's shared memory: an `Int32Array` of length 1 that starts at 0 and that the engine never writes. A request with `stopId`, an integer from −2147483648 through 2147483647, searches while `stopSignal[0]` holds that value. Once another thread changes it, the search stops as when its time runs out: minimax returns the last depth it completed and MCTS its tree so far, after a last progress report as usual, and the engine keeps its table or tree for the requests that follow. A stop before minimax completed depth 1 returns `search_incomplete` with the message `the analysis was stopped before depth 1 completed`, and before MCTS visited a move, with `the search ended before it visited a move`. A request without `stopId` reads nothing and searches as before. The 3x3 and 5x5 boards check `stopId` and ignore it, as they ignore the other limits; their analyses take a second at most.

To stop an analysis from the page, the Worker posts `stopSignal` to the page once. A view of shared memory can be posted only on a cross-origin isolated page, which threads need too ([headers](#headers)); elsewhere `postMessage` throws a `DataCloneError`. On any page the Worker itself can store to it from `onProgress`, for example to stop once the lines are clear enough. Through 0.13.1 the only way to stop a search was to terminate its Worker, which loses the table or tree, and with the 5x5 board the unpacked table.

The page gives each request a value of its own, and stores it before it sends the request:

```ts
// The Worker
const engine = await createEngine({ wasmUrl });
self.postMessage({ type: "stopSignal", stopSignal: engine.stopSignal });
self.onmessage = ({ data }) => {
  self.postMessage({ type: "result", stopId: data.request.stopId, result: engine.analyze(data.request) });
};

// The page
let stopSignal; // from the Worker's first message
let latest = 0;
function analyze(request) {
  latest += 1;
  Atomics.store(stopSignal, 0, latest);
  worker.postMessage({ request: { ...request, stopId: latest } });
}
function stop() {
  latest += 1;
  Atomics.store(stopSignal, 0, latest);
}
```

So `stop()`, or a new request, stops the request before it even if that one has not started yet, and never one sent after it. A flag that each search cleared when it started would lose a stop sent before the search started, and a flag that it did not clear would stop the next search.

Minimax reads `stopSignal` every 256 positions and when a progress callback returns. MCTS reads it every 64 simulations. Measured in Node with the package of 0.14.0 on the development machine, after `d4 c3`, 12 stops at random times in the first 5 seconds: minimax returned 0.1 to 0.7 ms after the other thread's store, on one thread and on four, and MCTS 0.3 to 0.5 ms, once 58 ms on four threads, when the store came while it pruned its full tree, which it finishes first, as when its time runs out ([mcts.md](mcts.md#memory)). Stopped from a cross-origin isolated page, Chromium 151, Firefox 153, and WebKit 26.5 returned 0.2 to 0.6 ms after the store, for both searches on one thread and on four.

## Table size

The 7x7 search keeps what it has searched in a transposition table, which the engine makes when it is created and holds for as long as it lives. (An [MCTS](#mcts) engine holds its tree there instead.) `createEngine({ hashMb })` sets the most memory it may take, an integer from 1 through 2048 MiB, 64 by default, as the native engine's `--hash-mb`; the table takes the largest power of two not above it, as the native engine's does, and `engine.info.hashMb` reports the size it has, 0 for an engine without the 7x7 board. The 5x5 board's search takes 32 MiB whatever `hashMb` is. A `hashMb` that is not an integer from 1 through 2048 is a `TypeError`, as for the other options. Through 0.8.0 the table was 16 MiB: with `hashMb: 16` a new engine on one thread returns exactly what 0.8.0 returned. With the default a search to a fixed depth returned the same moves and evaluations in all of 65 requests, with other `nodes` in 9 of them and a longer principal variation in 3, and a timed search can reach another depth; how the table's size changes the time a search takes is under [Speed](#speed).

The engine's memory is shared between its threads, so it cannot move when it grows, and a browser sets aside its largest size when it is made. `createEngine` makes it as large as the engine's options need and no larger: the tables, 16 MiB for the rest (the 3x3 board, whose table unpacks to about 2 KB, included), 32 MiB more with the 5x5 board, and 2 MiB for each thread after the first, so 80 MiB by default and 2,638 MiB at most (a 2048 MiB table, both boards, and 256 threads). The engine file allows a memory of up to 4 GiB, the most a 32-bit WebAssembly memory can address; through 0.9.0 it allowed 2 GiB, and the largest table was 1024 MiB. Measured in Node, an engine with a 16 MiB table needs 19 MiB and one with a 1024 MiB table and 16 threads 1,088 MiB, also for the heaviest requests: five lines from the empty board for 10 s and from a late position to the end of the game, a 10 s search on one thread and on 16, 30 analyses in a row, a net given as `net`, and 25 lines of a 5x5 position of 8 stones after other positions. Told that it has 256 processors, Node runs the same requests on 64 threads in 137 MiB (206 given), on 256 in 348 MiB (590 given), and on 256 with both boards in 1,354 MiB with a 1024 MiB table (1,614 given) and 2,378 MiB with a 2048 MiB table (2,638 given): about 1.1 MiB for each helper, as on 16 threads. A longer search or more lines needs no more; what grows with the options is the tables and, on threads, a 1 MiB stack for each helper while a search runs. The memory starts at that size and never grows, since Emscripten grows a memory by at least 5% of its size, room that a memory sized to a large table does not have; a browser takes a page from the system only when the engine first writes it. A browser can refuse the memory, on a phone for example. Then `createEngine` rejects, before it downloads the engine file or the 5x5 table, with an `EngineLoadError` whose `code` is `"out_of_memory"` and whose `reason` names the memory the tables need; another engine with a smaller `hashMb` or fewer threads can then be created. The smoke test shows this with a `WebAssembly.Memory` that refuses more than 200 MiB, and in Node limited to 512 MiB a module (`--wasm-max-mem-pages=8192`), where a 1024 MiB table is refused and a 256 MiB one works. A phone was not tested.

None of those requests ran out of the memory `createEngine` makes. With a memory made smaller by hand, `analyze` throws instead of returning a result: a `RuntimeError` (`Aborted()`) when an allocation fails, and an embind `BindingError` (`parameter 0 has unknown type`) when what did not fit was a helper thread's stack, whose allocation Emscripten's `pthread_create` does not check, so that the thread overwrites the start of the engine's memory. Every later `analyze` throws as well, so the engine cannot be used again: `dispose()` still frees it, and another engine can be created.

## Threads

`createEngine({ threads })` has that many threads search each 7x7 position together, as the native engine's `--threads` does ([api.md](api.md#minimax-command-line)): they share the table, and the calling thread alone reports and decides `exact`, so a result is called exact on the same terms as with one thread. `threads` is an integer from 1, 1 by default; anything else is a `TypeError`. An engine never has more threads than `threadSupport().maxThreads`, so asking for more is not an error, and `engine.info.threads` reports the threads it has. The 3x3 and 5x5 boards are analyzed on one thread, and an engine without the 7x7 board has `threads` 1.

```ts
import createEngine, { threadSupport } from "@poe2/engine-wasm";

console.log(threadSupport()); // { maxThreads: 8 }, or { maxThreads: 1, code, reason }
const engine = await createEngine({ wasmUrl, threads: 4 });
console.log(engine.info.threads, engine.info.maxThreads); // 4 8
```

The package has one engine file, `poe2-engine.mjs` with `poe2-engine.wasm`, built with WebAssembly's threads: its memory is shared, and each thread after the first is a Worker that runs the same script on that memory. With one thread, the default, the engine starts no Worker and runs on any page, isolated or not, and with the table of 0.8.0 (`hashMb: 16`) a request on a new engine, or after `reset()`, returns what it returned in 0.8.0. On several threads a search can return a different move, evaluation, or `nodes` from one run to the next, as natively, and `nodes` counts the positions every thread searched; an exact result is the same whatever the threads.

`threadSupport()` says, without downloading anything, how many threads an engine created there can search with: `{ maxThreads }`, the logical processors the browser reports (`navigator.hardwareConcurrency`) up to 256, as natively, or `{ maxThreads: 1, code, reason }` with the first of these that holds:

| `code` | Why |
|---|---|
| `not_cross_origin_isolated` | the page is not cross-origin isolated (`crossOriginIsolated` is false) |
| `no_shared_memory` | there is no `SharedArrayBuffer` |
| `no_webassembly_threads` | WebAssembly does not accept a module with a shared memory and an atomic instruction |
| `no_workers` | `Worker` is not defined where `createEngine` runs |
| `one_processor` | the browser reports one logical processor |

`engine.info.maxThreads` is what `threadSupport()` returned when the engine was created. A site can ask for `threads` without checking first: where these checks find that they cannot work, the engine searches on one thread. A browser can pass the checks and still not start the Workers, and then `createEngine` rejects with `threads_failed` ([headers](#headers)); create the engine again with one thread. Firefox before 114 is expected to do that on an isolated page, because the threads' Workers are module Workers, which it does not have. That was not tested: the Firefox 89 of the tests did not isolate a page that sent the headers. Each thread is a Worker with its own copy of the engine's code. WebKit reports 8 logical processors on a machine with 8 cores or more and 4 on a smaller one, so there an engine has at most 8 threads. Node has threads without headers.

### Headers

A page is cross-origin isolated, and so can share memory between Workers, when it is served with both of these headers:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Under that policy every Worker script needs `Cross-Origin-Embedder-Policy: require-corp` too: the site's own Worker that creates the engine, and `poe2-engine.mjs`, which each of the engine's threads runs. The simplest rule is to send both headers on every response of the site, `304 Not Modified` included. Measured in Chromium 151, Firefox 153, and WebKit 26.5:

- With the headers on the page alone, the page is isolated, but every browser refuses to start the site's Worker.
- When `poe2-engine.mjs` comes without `Cross-Origin-Embedder-Policy`, the browsers refuse its Workers, and `createEngine` rejects with an `EngineLoadError` whose `code` is `"threads_failed"` instead of waiting for them. The Worker can still create an engine with one thread.
- WebKit checks the header on a `304 Not Modified` response, not on the copy it cached. A server that sends 304 without the headers (Vite's development and preview servers do with `server.headers` and `preview.headers`) makes WebKit refuse the threads of the second engine with threads, or of the first after a reload: `threads_failed`. Chromium and Firefox use the cached headers.
- `Cross-Origin-Embedder-Policy: credentialless` isolates the page in Chromium and Firefox but not in WebKit, where `threadSupport()` returns `not_cross_origin_isolated`.

The headers change more than the engine. Under `require-corp` the page loads an image, script, or frame from another origin only when that response has a `Cross-Origin-Resource-Policy` header or is requested with CORS (a `crossorigin` attribute), so embeds, analytics, and images from other hosts can stop loading. Under `same-origin` the page and a window of another origin that it opens, or that opened it, cannot reach each other (`window.opener` is null), which breaks pop-ups that sign in or pay and report back. A site can send the headers on the pages that analyze and nowhere else; the other pages keep working as before.

### Workers

- Call `analyze` from a module Worker, as with one thread. An engine with threads also works on the page's own thread in all three browsers, where its threads wait by spinning, but it blocks the page for the whole search.
- `createEngine` starts one Worker for each thread after the first, which loads the engine file and waits. A search hands each of them a thread and joins it before `analyze` returns, so `analyze` can be called any number of times in a row without returning to the event loop (tested 30 in a row in each browser and in Node).
- `engine.dispose()` ends the engine's Workers and lets its memory go, and so does terminating the Worker that created the engine. A search is stopped through `engine.stopSignal` ([Stopping an analysis](#stopping-an-analysis)). In Node a process can exit while an engine is alive.
- Firefox lets a site have 512 Workers at once, the site's own and every engine's together, and holds back any Worker past that until another has ended. An engine with n threads has n − 1 Workers, and a Worker that `dispose()` ended counts for a few milliseconds more. In Firefox 162 an engine whose Workers are held back loads once enough others have ended, and until then `createEngine` waits. Firefox up to 153, ESR 153 included, freezes the thread that created a held-back Worker when that Worker starts: the page, or the site's Worker that holds the engine, stops answering. Firefox 154 and later do not ([research-log.md](research-log.md), 2026-12-08). So in Firefox, keep the threads of a site's engines, with those disposed a moment before, under 512 in all. One engine of 256 threads fits even while it replaces another. Two fit beside one Worker of the site's own, but not while one of them replaces another. Chromium 151 and WebKit 26.5 ran three engines of 256 threads at once.
- An engine with more than one thread analyzes one position at a time: `analyze` called from `onProgress` returns the error `invalid_request`, because every thread's Worker is busy and a thread that cannot get one would stop the module. With one thread it works as before.
- Each thread takes a 1 MiB stack from the engine's memory, which is sized for it ([table size](#table-size)); the deepest search needs about 32 KiB.

### Bundlers

`index.mjs` imports the engine's script, `poe2-engine.mjs`, as 0.8.0 did, so a bundler puts it into the site's own script, a classic Worker's too (Vite's default worker format, `iife`), and an engine with one thread needs no other file than `poe2-engine.wasm`. The script starts an engine by itself only in a Worker named `em-pthread`, as the threads' Workers are, so in the site's own Worker it does nothing until `createEngine` calls it. The build replaces the top-level `await` with which Emscripten's script tells such a Worker in Node, since a classic Worker's script cannot have one (`wasm/thread_start.cmake`).

Each thread after the first is a Worker that loads `poe2-engine.mjs` again as a file of its own, by its URL, `new URL("./poe2-engine.mjs", import.meta.url)`, which Vite copies into a build like the other files. It must come from the page's origin, since a browser runs a Worker only from there. `scriptUrl` names it where the package's own URL does not, as `wasmUrl` names the WebAssembly file; an engine with one thread never requests it. Vite also builds the script's own `new Worker(new URL("poe2-engine.mjs", import.meta.url))` into a Worker file of its own (about 32 KB), which the engine never starts, since `createEngine` gives the threads the script's URL. With Vite, name the files with `?url` imports, and send the headers from the development and preview servers on every response, which `server.headers` and `preview.headers` do not do for `304 Not Modified`:

```ts
import createEngine from "@poe2/engine-wasm";
import wasmUrl from "@poe2/engine-wasm/poe2-engine.wasm?url";
import scriptUrl from "@poe2/engine-wasm/poe2-engine.mjs?url";

const engine = await createEngine({ wasmUrl, scriptUrl, threads: 4 });
```

```js
// vite.config.js
const isolation = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};
// Set before Vite's own middleware, so its 304 responses have them too.
const isolate = (server) => {
  server.middlewares.use((request, response, next) => {
    for (const [name, value] of Object.entries(isolation)) response.setHeader(name, value);
    next();
  });
};
export default {
  plugins: [{ name: "isolation", configureServer: isolate, configurePreviewServer: isolate }],
  worker: { format: "es" },
};
```

This was tested with Vite 8.4, its development server and a production build, in Chromium 151, Firefox 153, and WebKit 26.5, with the `?url` imports and with the packaged URLs. With `server.headers` and `preview.headers` instead, WebKit refused the threads of the second engine with threads behind either server (above). A site built as for 0.8.0, with Vite's default worker format and a classic Worker, builds and analyzes on one thread in the three browsers and in Firefox 89, Chromium 93, and WebKit 16.4, with the `?url` imports and without, and requests no other engine file than `poe2-engine.wasm`. Vite warns that the package's `node:url`, `node:fs/promises`, `node:module`, and `node:worker_threads` are left out of the browser build; the package uses them only in Node. Webpack was not tested.

### Speed

Measured with the package of 0.9.0 in a Worker of an isolated page on the development machine (Ryzen 7 7700: 8 cores, 16 logical processors, of which WebKit reports 8). Positions searched in 1,000 ms after `d4 c3`, median of seven searches, each on a new engine in a new Worker, and in parentheses against 0.8.0, whose table was 16 MiB:

| Engine | Chromium 151 | Firefox 153 | WebKit 26.5 |
|---|---:|---:|---:|
| 0.8.0 | 4.86M | 4.27M | 4.85M |
| one thread | 5.02M (1.03) | 5.04M (1.18) | 5.13M (1.06) |
| 2 threads | 9.63M (1.98) | 9.75M (2.28) | 9.47M (1.95) |
| 4 threads | 18.67M (3.84) | 18.67M (4.37) | 18.32M (3.78) |
| 8 threads | 33.51M (6.89) | 33.68M (7.89) | 32.56M (6.72) |
| 16 threads | 42.51M (8.74) | 42.56M (9.97) | |
| one thread, `hashMb: 16` | 5.40M (1.10) | 5.38M (1.25) | 5.38M (1.10) |

Firefox here is a Mozilla build started without remote control, each engine file in a session of its own and the median of three sessions; the Firefox of Playwright's image runs WebAssembly with its baseline compiler only, at a sixth of the speed. The last row is the same engine with the table of 0.8.0, from a run of its own: an engine searches about 7% fewer positions a second in a table of 64 MiB than in one of 16 MiB, as the native engine does, since more of its lookups miss the processor's cache. With its table of 64 MiB too, the native engine searches 7.29M positions a second on one thread, 13.37M on 2, and 24.91M on 4, so a browser searches 0.69 to 0.70 of its positions on one thread and 0.71 to 0.75 on 2 and 4.

More positions are not a faster analysis: threads search some positions twice, and a larger table saves a search positions. How much sooner a timed search reaches a depth, as the geometric mean over 30 positions of the time one thread takes to reach its deepest depth in 2,000 ms divided by the time the threads take, and the same for the exact result, over the 10 positions where one thread reached it:

| Threads | Chromium depth | exact | Firefox depth | exact | WebKit depth | exact |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1.60 | 1.74 | 1.56 | 1.71 | 1.48 | 1.60 |
| 4 | 2.23 | 2.84 | 2.29 | 2.96 | 2.23 | 2.67 |
| 8 | 3.09 | 4.45 | 3.02 | 4.15 | 2.99 | 4.07 |

Read these to about 0.2: three runs of Chromium with a table of 16 MiB gave 2.43, 2.61, and 2.62 on 8 threads. The native engine gets 1.58, 2.39, and 3.22 to a depth and 1.65, 3.03, and 4.77 to the exact result in the same measurement ([research-log.md](research-log.md), 2026-12-08).

The table's size is part of these figures. The same measurement with the table of 0.8.0 (`hashMb: 16`) and with the default, each against one thread with 16 MiB:

| Threads | Table | Chromium depth | exact | Firefox depth | exact | WebKit depth | exact |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 64 MiB | 0.97 | 1.11 | 0.97 | 1.09 | 0.96 | 1.08 |
| 2 | 16 MiB | 1.48 | 1.67 | 1.48 | 1.65 | 1.42 | 1.59 |
| 2 | 64 MiB | 1.46 | 1.77 | 1.53 | 1.77 | 1.47 | 1.80 |
| 4 | 16 MiB | 2.09 | 2.94 | 2.09 | 2.78 | 2.03 | 2.58 |
| 4 | 64 MiB | 2.17 | 3.22 | 2.19 | 3.10 | 2.11 | 2.86 |
| 8 | 16 MiB | 2.43 | 4.36 | 2.63 | 4.27 | 2.34 | 3.73 |
| 8 | 64 MiB | 3.05 | 4.94 | 2.87 | 4.49 | 2.79 | 4.38 |

In these searches of 2,000 ms the larger table brings 8 threads to a depth a tenth to a fifth sooner and every number of threads to the exact result sooner, and one thread to a depth 3 to 4% later. For one thread that turns with the length of the search, since a search fills a table of 16 MiB within a second. One thread in Chromium reaches the deepest depth it reaches with both tables 3%, 4%, and 2% later with 64 MiB in searches of 500, 1,000, and 2,000 ms, and 2% and 14% sooner in searches of 5,000 and 10,000 ms; at 10,000 ms it was sooner in 17 of the 20 positions that are not near the end of the game, by up to 1.75 times (the other 10 end within 0.3 s with either table). The native engine turns the same way: 9% later in searches of up to 2,000 ms, and 3% and 12% sooner in searches of 5,000 and 10,000 ms. 256 MiB gave Chromium no more than 64 in searches of 2,000 ms (3.04 and 4.83 on 8 threads). A site whose searches are short and on one thread can ask for 16 MiB.

One thread is faster than in 0.8.0 because the engine file is built with link-time optimization, which more than makes up for what WebAssembly's threads cost a search, and copies blocks of memory inline with vector instructions, and because the search now inlines three calls it makes at every node and updates gains without branches; Node searches 1.14 times the positions of 0.8.0 with a table of 16 MiB and 1.03 to 1.09 times with the default. With a table of 16 MiB each of 2 and 4 threads searches 0.93 and 0.88 of one thread's positions in Chromium, 0.94 and 0.89 in Firefox, and 0.91 and 0.86 in WebKit, where the native engine's search 0.89 and 0.84: threads that search together read and write a table entry as three atomic words and store them with exchanges, since every atomic access of WebAssembly costs WebKit and Firefox more than it costs native code ([research-log.md](research-log.md), 2026-12-07 and 2026-12-08). `createEngine` takes 28 to 42 ms in Chromium with 1 to 16 threads, 31 to 43 in Firefox, and 33 to 45 in WebKit with 1 to 8, once the files are in the browser's cache. That is about 15 ms more than with a table of 16 MiB, because the engine clears its table: in Node `createEngine` takes 9, 24, and 79 ms with 16, 64, and 256 MiB, and `reset()` 0.3, 2, and 9 ms.

The engine file, `poe2-engine.wasm`, is 1,059 KB (207 KB compressed) and its script `poe2-engine.mjs` 63 KB, up from 577 KB and 48 KB in 0.8.0.

## Browser support

The engine file, `poe2-engine.wasm`, computes the layer of a `pattern-gain-v2`, `pattern-gain-v3` or `pattern-gain-v4` net ([nets.md](nets.md#the-layer-of-pattern-gain-v2)) with WebAssembly's 128-bit vector instructions. Browsers have them from Chrome 91, Firefox 89, and Safari 16.4, and Node from 16.4; an older browser cannot compile the file. So `createEngine` first asks whether the browser accepts a 31-byte module that uses a vector instruction (`WebAssembly.validate`, which downloads nothing). Where it does not, `createEngine` rejects with an `EngineLoadError` whose `code` is `"unsupported_browser"`, before it downloads the engine file or the 5x5 table. (Its other codes are `"out_of_memory"`, about the [table size](#table-size), and `"threads_failed"`, about [threads](#threads).) Through 0.7.0 the engine file had no vector instructions and ran in every browser with WebAssembly.

The engine file also runs in a shared memory, with one thread too. Browsers that keep `SharedArrayBuffer` from a page that is not cross-origin isolated still let WebAssembly make a shared memory there, and the engine runs on one thread in it, with one exception at the floor: Chrome 91 on Android. Chromium 91 (91.0.4472.77) turns on WebAssembly's threads only on the desktop or in a cross-origin isolated page, and ignores `shared` elsewhere; from Chromium 92 (92.0.4515.107) they are on everywhere and only the `SharedArrayBuffer` constructor is hidden. So Chrome on Android needs 92 for a page without the headers, and 91 for one with them. That is from Chromium's source, not from a test. Tested on a page without the headers, where a request returned what 0.8.0 returns: at the floor, Chromium 92.0.4498 (a build from before `SharedArrayBuffer` was hidden), Firefox 89, and WebKit 16.4; Chromium 94.0.4595, which hides `SharedArrayBuffer` there and still makes the shared memory; and Chromium 151, Firefox 153, and WebKit 26.5. Android and iOS were not tested. `createEngine` makes the memory before it downloads anything, and where the browser cannot make a shared memory, it rejects with `"unsupported_browser"` and the reason `this browser's WebAssembly cannot make a shared memory, which the engine runs in`.

```ts
import createEngine, { EngineLoadError } from "@poe2/engine-wasm";

const engine = await createEngine({ wasmUrl }).catch((error) => {
  if (error instanceof EngineLoadError) {
    // Tell the visitor that their browser is too old for the engine.
  }
  throw error;
});
```

The instructions are what makes a net with a layer fast in a browser. Positions searched in 1,000 ms after `d4 c3`, median of seven searches, each on a new engine, in a Worker on the development machine ([research-log.md](research-log.md), 2026-12-05, has a second position and Node):

| Engine file | Net | Chromium 151 | WebKit 26.5 |
|---|---|---:|---:|
| 0.4.0 | built-in `run1/g002` | 5.51M | 5.88M |
| 0.7.0 | built-in `run2/g000` | 3.09M (0.56) | 3.09M (0.53) |
| with vector instructions | built-in `run2/g000` | 4.91M (0.89) | 4.94M (0.84) |
| with vector instructions | `run1/g002` given as `net` | 5.56M (1.01) | 5.80M (0.99) |

Every file is compiled for the instructions (`-msimd128`), and `engines/minimax/src/gain_layer.cpp` also with `-msse4.1`: the layer's 128-bit code is written as x86 SSE4.1, and Emscripten turns it into WebAssembly's instructions. MCTS's selection and net evaluation use WebAssembly's 128-bit vector instructions directly (`wasm_simd128.h`). Elsewhere the compiler uses them where it can, above all to copy and clear memory 16 bytes at a time. Analyses are the same with either kind of layer code, so two tests guard the vector code. One disassembles the engine file (`llvm-objdump` from the SDK) and fails if it has none of the layer's multiply-adds (`i32x4.dot_i16x8_s`, from `_mm_madd_epi16`), which no other code makes. The smoke test requires one search with a layer net to give the native engine's move, evaluation, and node count.

## Evaluations and handicaps

`evaluationHalfPoints` is twice Player 1's final points minus Player 2's, less the handicap: positive favors Player 1, and 0 is a draw. `handicapHalfPoints` is what Player 2 starts with, an integer from 0 through 1000. The engine ranks moves by points, so a handicap shifts every evaluation by the same amount and changes no move, no order of lines, and no node count. MCTS is different: it plays for the win, so its evaluation is a chance of winning, and the handicap changes which games are won ([MCTS](#mcts)); with its net, `evaluationHalfPoints` is `null`.

When a request names no handicap, the default depends on the board. On the 7x7 board it is 14, the game's 7 points, the best estimate of the empty board's value ([rules.md](rules.md)), so that best play draws there too as far as is known. On a solved board it is twice the value of the empty board ([solved-boards.md](solved-boards.md#values)), so that perfect play draws and the empty board evaluates to 0: 14 (7 points) on 3x3 and 16 (8 points) on 5x5. The package exports them, so a site can show them without creating an engine:

```ts
import { defaultHandicapHalfPoints } from "@poe2/engine-wasm";

console.log(defaultHandicapHalfPoints); // { 3: 14, 5: 16, 7: 14 }
```

Through 0.17 the 7x7 board's default was 11, 5.5 points, so a 7x7 request without `handicapHalfPoints` now evaluates 3 half-points lower than it did then, and with MCTS its win rates count the games that end level as draws; one that names 11 returns what it did. Through 0.10.0 the 5x5 board's default was 11 too, so a 5x5 request without `handicapHalfPoints` evaluates 5 half-points lower than it did then. With a whole number of points as the handicap, as every board's default now is, a game can end in a draw, which a handicap of a half point more or less rules out.

`exact` is on the result and on every line. It is true when the evaluation is the result of perfect play and false when it is the engine's estimate. On the 3x3 and 5x5 boards it is always true. On the 7x7 board it is true when the search reached the end of the game with every move searched in full: of the two reports of a timed search's last depth, the first is an estimate and the second is exact, and a search stopped by `maxDepth` before the end of the game is an estimate.

## Board sizes

The package analyzes the 7x7 board by search and the 3x3 and 5x5 boards exactly ([solved-boards.md](solved-boards.md)). `supportedBoardSizes` is `[3, 5, 7]` and can be read without creating an engine. An engine analyzes the sizes it was created with:

```ts
import createEngine, { supportedBoardSizes } from "@poe2/engine-wasm";
import wasmUrl from "@poe2/engine-wasm/poe2-engine.wasm?url";
import tableUrl from "@poe2/engine-wasm/poe2-table-5x5.bin?url";

const engine = await createEngine({ wasmUrl, tableUrl, boardSizes: [5] });
const result = engine.analyze({
  moves: ["c3", "b2"],
  searchTimeMs: 1,
  boardSize: 5,
  multiPv: 25,
  handicapHalfPoints: 16,
});
```

`boardSizes` defaults to `[7]`, which downloads nothing more than before. With 5, `createEngine` downloads the table of the 5x5 board (`poe2-table-5x5.bin`, 2.7 MB, next to the `.wasm` file unless `tableUrl` names it) and unpacks it before it resolves. The table of the 3x3 board, the whole game in 504 bytes, is in the engine file, so 3 downloads nothing more. `engine.info.boardSizes` lists what the engine holds, in increasing order, and a request for another size returns the error `unsupported_board_size`. An engine created without 7 takes no memory for the 7x7 search. When the 5x5 table cannot be downloaded or is not a table this engine can use, `createEngine` rejects with a `TableLoadError` whose `code` is `"table_unavailable"` or `"invalid_table"` and whose `reason` says why.

A request names its board with `boardSize`, 7 by default. On the 3x3 board:

- `moves` is in `a1`–`c3` notation and `multiPv` accepts 1–9, so 9 lines always cover every legal move.
- Every evaluation comes from the table: `nodes` is always 0, and the principal variation of every line reaches the end of the game.
- `completedDepth` is the number of empty squares, `searchTimeMs`, `maxDepth`, `maxNodes`, and `stopId` are checked as on the 7x7 board and then ignored, and `onProgress` is called once, with what `analyze` then returns.
- Measured in Node on the development machine, `createEngine({ boardSizes: [3] })` takes 13 ms and an analysis with every line 0.04 ms (median of 2,000 random positions; the first after `createEngine` takes about 4 ms). No browser was timed.

The empty 3x3 board is worth 7 points to Player 1: b2 is worth 7, an edge square 2, and a corner −1.

On the 5x5 board:

- `moves` is in `a1`–`e5` notation and `multiPv` accepts 1–25. Asking for more lines than the position has groups of moves returns them all, so 25 lines always cover every legal move.
- There is no time limit. `searchTimeMs`, `maxDepth`, `maxNodes`, and `stopId` are checked as on the 7x7 board and then ignored.
- `completedDepth` is the number of empty squares. `nodes` counts the positions searched to find the evaluations, and is 0 when the table held them: every position with at most 7 stones.
- `onProgress` is called once, as soon as every evaluation is known. Its lines carry the moves the table knows, which can be the move alone. `analyze` then follows the first line to the end of the game and returns; the result differs from the report only in the first line's `principalVariation` and the result's own.
- An analysis cannot be interrupted, and a new engine has to unpack the table again, so let a running analysis finish instead of terminating its Worker.

Measured in a Worker in Chromium 151 and WebKit 26.5 on the development machine: `createEngine` with the table takes 1.2 seconds. A position with at most 7 stones reports at once and returns 0.06 seconds later (0.3 at worst). A position with 8 stones, the slowest kind, reports after 0.45 seconds (1.0 at worst), one with 9 stones after 0.26 (0.65 at worst), and later positions faster still. An engine can analyze any number of positions one after another without slowing down. It holds the unpacked table (12 MB) and 32 MiB of search memory.

## Nets

The engine analyzes with its built-in net unless it is given the bytes of a net file:

```ts
const net = await (await fetch(netUrl)).arrayBuffer();
const engine = await createEngine({ wasmUrl, net });
console.log(engine.info.net); // { name: "run1/g000", id: "633309adb322", sha256: "…", design: "pattern-gain-v1" }
```

`net` accepts an `ArrayBuffer` or any view of one, such as a `Uint8Array`. The engine checks the file exactly as the native engine's `--net` does. When it cannot use the file, `createEngine` rejects with a `NetLoadError` whose `code` is `"invalid_net"` and whose `reason` says why, for example `net file is damaged: its integrity check does not match its contents` or `net design "pattern-gain-v9" is not supported by this engine (supported: pattern-gain-v1, pattern-gain-v2, pattern-gain-v3, pattern-gain-v4)`; it rejects with a `TypeError` when `net` is not binary data. `engine.info` reports `engineVersion`, `apiVersion`, the net `designs` the engine supports, the `net` it analyzes with, its `boardSizes`, its table's `hashMb`, its `threads`, `maxThreads`, its 7x7 `search`, `"minimax"` or `"mcts"`, and that search's `evaluator` ([Without a net](#without-a-net), [MCTS](#mcts)). An MCTS engine reads MCTS's nets, which minimax refuses, and minimax's nets are refused by it ([MCTS nets](#mcts-nets)); for an MCTS engine `designs` and `net` are MCTS's.

Since 0.15.0 the package ships the minimax nets a site may offer, as `nets/<run>-<generation>.poe2net`, which `package.json` exports, and lists them in `nets`, strongest first:

```ts
import createEngine, { nets } from "@poe2/engine-wasm";
import netUrl from "@poe2/engine-wasm/nets/run1-g002.poe2net?url";

const chosen = nets.find((net) => net.name === "run1/g002");
const engine = await createEngine({ wasmUrl, net: await (await fetch(netUrl)).arrayBuffer() });
console.log(engine.info.net.sha256 === chosen.sha256); // true
```

| Net | Design | Its gate, at 100 ms a move |
|---|---|---|
| `run4/g000`, built in | `pattern-gain-v4` | 52.5% against `run3/g000`, 754 games, `holdout-v3` |
| `run3/g000` | `pattern-gain-v3` | 54.1% against `run2/g000`, 426 games, `holdout-v3` |
| `run2/g000` | `pattern-gain-v2` | 56.6% against `run1/g002`, 334 games, `holdout-v2` |
| `run1/g002` | `pattern-gain-v1` | 52.8% against `run1/g001`, 386 games, `holdout` |
| `run1/g001` | `pattern-gain-v1` | 66.2% against `run1/g000`, 136 games, `holdout` |
| `run1/g000` | `pattern-gain-v1` | 91.7% against the v0.1 engine, which had no net, 84 games, `holdout` |

An entry of `nets` gives the net's `name`, `id`, and `sha256` as `engine.info.net` reports them once the net is loaded, its `design`, its `file` in the package, whether it is the one `builtIn` net, and the `gate` it won to be kept (`models/index.csv`): its `scorePercent` against `against` over `games` games from the opening book `book`. Strongest first means that each net won its gate against the next. Scores from different books cannot be compared: `holdout` is the book every result used through 2026-11-18, and `holdout-v2` the balanced one ([evaluation.md](evaluation.md)). The `id` of `run1/g000` and `run1/g001` is not the start of their `sha256`, since they keep the IDs earlier records gave them ([nets.md](nets.md#names-and-ids)), so compare a loaded net by `sha256`. The built-in net's file is shipped too, though an engine given no `net` analyzes with it without downloading anything. Each file is 11 to 28 KB, and a site's build includes only the files it names. The package's smoke test loads every listed net, checks it against its entry, and requires one search with each to be what the native engine returns with `--net` and the same file. The list is `wasm/nets.csv`, which a test checks against the net files, `models/index.csv`, and the built-in net, and to which `poe2-train handoff --apply` adds each net it installs as the built-in one ([training-workflow.md](training-workflow.md#candidate-handoff)). MCTS's nets are listed apart, in `mctsNets` ([MCTS nets](#mcts-nets)).

See [nets.md](nets.md) for the file format and the built-in net.

### Without a net

Since 0.16.0 minimax can also judge positions without a net, as the engine did before nets (v0.1):

```ts
const engine = await createEngine({ wasmUrl, evaluator: "two-ply-closure" });
console.log(engine.info.evaluator); // "two-ply-closure"
```

`evaluator` is how minimax judges a 7x7 position at the end of a line: `"pattern-gain"`, the default, with the net, or `"two-ply-closure"`, the exact result of the next two placements, each side placing its best stone, scored by the board alone. That is the native engine's `--evaluator two-ply-closure`, and an analysis with it is the same as the native engine's: the smoke test requires one search to be. It is the evaluator of the v0.1 engine, but not that engine, whose search has changed since. `run1/g000`, the first net, scored 91.7% against the v0.1 engine (84 games at 100 ms a move, `holdout`), and each later net beat the one before it. `supportedEvaluators` lists both values, anything else is a `TypeError`, MCTS's evaluators included ([MCTS](#mcts)), and `engine.info.evaluator` reports the one given or the default. Through 0.16.0 it was `null` with `search: "mcts"`. The `"two-ply-closure"` evaluator reads no net, so `net` given with it is a `TypeError`; `engine.info.net` still names the built-in net it holds. The 3x3 and 5x5 boards are analyzed exactly either way. Without `evaluator`, an engine analyzes as in 0.15.0.

## MCTS

PUCT uses the same [play settings](mcts.md#puct) as the native engine. With
`mcts-v4` and `mcts-v5` (including the built-in net) the policy temperature is
1.25 and the first-play reduction is 0.3. Earlier designs keep 1 and 0.2.

`createEngine({ search: "mcts" })` analyzes the 7x7 board with the Monte Carlo tree search of the native `poe2_mcts` ([mcts.md](mcts.md)) at its default settings: PUCT guided by MCTS's own net, which gives each position the side to move's chance of winning and each move a prior, and plays for the win. Its built-in net is `mcts12/g000`, and `net` gives another ([MCTS nets](#mcts-nets)). Through 0.16.0 it searched with random playouts, which `evaluator: "random-playouts"` still does ([Random playouts](#random-playouts)). `search` is `"minimax"`, the default, or `"mcts"`; anything else is a `TypeError`, and `supportedSearches` lists them without creating an engine. `engine.info.search` reports it. An engine searches one way: to use both, create two engines. The 3x3 and 5x5 boards are analyzed exactly by either.

```ts
import createEngine, { supportedSearches } from "@poe2/engine-wasm";

console.log(supportedSearches); // ["minimax", "mcts"]
const engine = await createEngine({ wasmUrl, search: "mcts" });
console.log(engine.info.evaluator, engine.info.net.name); // policy-value mcts12/g000
const result = engine.analyze({ moves: ["d4", "a1", "c4"], searchTimeMs: 60_000, maxNodes: 20_000, multiPv: 3 });
console.log(result.bestMove, result.lines[0].winRate, result.lines[0].visits); // e4 0.997658… 15846
```

With `search: "mcts"`, `evaluator` is MCTS's: `"policy-value"`, the default, PUCT with the net, or `"random-playouts"`, UCB1 with random playouts, which reads no net, so `net` given with it is a `TypeError`. `supportedMctsEvaluators` lists both, anything else is a `TypeError`, minimax's evaluators included, and `engine.info.evaluator` reports the one in use. Through 0.16.0 it was `null`, and any `evaluator` with `search: "mcts"` was a `TypeError`.

Natively, at 100 ms a move on the shuffled `holdout-v3` book at 7 points, the search with `mcts4/g000` scored 58.3% against `mcts2/g000`'s in its gate (264 games, 95% interval 51.7% to 64.6%) and 59.8% against minimax with its built-in net (200 games, 51.3% to 67.4%) ([research-log.md](research-log.md), 2026-12-15). On a graph of positions, which its search became after 0.20.0, it beat 0.20.0's tree with 58.2% in its gate on `holdout-v3` at 7 points (194 games, 53.6% to 63.9%) and scored 62.5% against minimax on `development-v3` (200 games, 55.1% to 70.1%) ([research-log.md](research-log.md), 2026-12-16). With a first-play reduction of 0.2, the default from 0.22.0 through 0.23.0, it beat 0.21.0's search with 53.1% in its gate on `holdout-v3` at 7 points (432 games, 50.2% to 56.2%) and scored 63.5% against minimax on `development-v3` (200 games, 55.9% to 70.7%), where 0.21.0's scored 62.0% on the same openings ([mcts.md](mcts.md#puct)). `mcts2/g000`'s search had scored 66.2% against random playouts in its gate and 56.0% against minimax (136 and 200 games, at 5.5 points on `holdout-v2`), where random playouts scored 26.6% ([research-log.md](research-log.md), 2026-12-13).

A request is the same as for minimax, and so is the shape of the result, with these meanings:

- `nodes` is the root's visits and `maxNodes` stops the search once it has that many. On one thread a search with `maxNodes` gives the same result every time and on every device: the request above returns `e4`, the principal variation `e4 d3 d5 c5 e3 e2 b5 c6 c3 d2 b4 b6 c2 d6 e6 e5 f4 f3 b3`, and a `winRate` of 0.9977, as `poe2_mcts` does with `go nodes 20000` (with 0.21.0, which had no first-play reduction, `e4 d3 d5 f3 e3 e5 e2 c3 c2 d2` and 0.9944; through 0.20.0, which searched a tree, `e4 d3 d5 f3 e3 e5 e2 c3 c2` and 0.9944; through 0.18.0, with `mcts2/g000`, `e4 d5 d3 c2 c3` and 0.9525). The net's values and priors are computed with `exp` in floating point, which could differ between C libraries; for 202 openings of `holdout-v3` (every 20th) the package in Node returned the native engine's best move, principal variation, and win rate (to the 4 decimals it prints) every time with `mcts4/g000`, as it did for 201 openings of the holdout book with `mcts2/g000`. A timed search depends on the device's speed, as minimax's does.
- `lines` are the moves of the position, the chosen move first and the rest by visits, each group of moves that turn or mirror into each other once, as with minimax. Each line also has `visits`, the simulations that went through its move, `winRate`, Player 1's chance of winning from 0 to 1 after the handicap as those simulations found it, the net's chance for a position they stopped at or the result of a game they finished (a draw counts half), and `drawRate`, the share of them that finished in a draw. Player 1 wins `winRate - drawRate / 2` of them and loses `1 - winRate - drawRate / 2`. The net gives no chance of a draw, so `drawRate` counts only finished games, which need a whole-point handicap, an even `handicapHalfPoints`, to draw, such as the default 7 points; against 5.5 points it is 0. PUCT chooses the visited move with the highest `Q - 1 / sqrt(visits)`, where `Q` is `winRate` for Player 1 to move and `1 - winRate` for Player 2. Ties favor more visits, then the lower square index. The penalty leaves the reported win rate unchanged. Random playouts choose the most visited move.
- `evaluationHalfPoints` is `null`, the result's and each line's: the net gives chances of winning, not margins, so `winRate` is the evaluation. Through 0.16.0 it was the random playouts' mean margin, which `"random-playouts"` still gives.
- Each line's `principalVariation` begins with its move and follows the most visited move from each position after it, as far as the tree goes. `exact` is always false, even at the end of the game.
- `completedDepth` is the average number of moves from the position to where the search's simulations left the tree, the node each one judged by the net, finished, or found no room for, rounded down to two decimals as the native engine's `info depth` gives it; `selectiveDepth`, which only MCTS results have, is the most (Lc0's depth and seldepth). After `d4 a1 c4`, 20,000 simulations reach depth 11.26 and selective depth 24 (6.50 and 16 with 0.21.0, which had no first-play reduction, and 5.60 and 13 through 0.20.0), and 9.88 and 36 with `mcts2/g000` (3.24 and 5 with 0.21.0). A site can show the fraction as progress toward the next whole depth. Through 0.18.0 `completedDepth` was the average's whole part.
- `onProgress` is called after a simulation that makes another move the most visited (the first included), after a simulation when 500 ms have passed since the start or the last report, and last with what `analyze` returns. Each report is what the search would have returned had it stopped then, with every field; reporting only reads the tree, so a search with `maxNodes` returns the same result with or without `onProgress`, and so do its reports. The request above reports twice: after the second simulation, when `e4` becomes the most visited and stays so, and with the result (with `mcts2/g000`, 4 times: 3 changes of the visit leader, the last after 605 simulations, then the result; 16 times with 0.21.0, which had no first-play reduction). The first simulation judges the position itself, so the first report comes after the second.
- `maxDepth` stops the search once its `completedDepth`, its simulations' average depth, reaches it, as Lc0's `go depth` does, so a search with it gives the same result on every device on one thread, as one with `maxNodes` does. A depth the simulations never reach, such as one beyond the end of the game, leaves the search to its other limits.
- `handicapHalfPoints` is Player 2's starting score in half-points. The net reads the adjusted margin. With 0.24.0's built-in `mcts12/g000`, a fresh one-thread search after `d4 c3` at 20,000 visits gives Player 1 a `winRate` of 0.864 at the default 7 points, 0.967 at 5.5, 0.997 at zero and 0.002 at 20. The training games covered handicaps of 4 to 10 points. Treat estimates far outside that range as rough. The older `mcts2/g000` learned only at 5.5 points, so its early predictions change too little with the handicap ([research log](research-log.md), 2026-12-14).
- An MCTS engine searches on the `threads` it was created with, as a minimax engine does: they share one tree without locks ([mcts.md](mcts.md#threads)), and each thread after the first is a Worker. With more than one, a search with `maxNodes` stops at exactly that many visits, but its result can change from one run to the next; with one, the default, it is the same on every device. Natively four threads with the built-in net run about 1.9 times one thread's simulations a second (and beat 0.20.0's four threads 57.5% at 100 ms a move, 200 games on `development-v3` at 7 points, 53.1% to 62.5%; before the threading speed-up, four threads against one on the graph scored 51.7% in 200 games); through 0.20.0, which searched a tree, four threads against one scored 53.2% (400 games on `holdout-v2` at 5.5 points, 48.1% to 58.6%), and with random playouts 55.2%. Through 0.16.0 PUCT searched on one thread natively, and through 0.12.0 the package's MCTS searched on one thread whatever `threads` said.
- An analysis continues the tree of the analysis before it when its position is that one's or follows it by moves the tree holds, at the same handicap, as the native engine does ([mcts.md](mcts.md#tree-reuse)): the node of the position becomes the root and keeps what the search found below it. Stepping forward through 21 games of the search's own moves at 20,000 visits, an analysis started with 0.59 of them already done on average (the median 0.71; with 0.20.0's tree). The visits it reuses count toward `nodes` and `maxNodes`, so the same analyses from a new engine, or after `reset()`, return the same results on every device, and a fixed-strength opponent with `maxNodes` decides each move on that many visits. With the net the search keeps one node for a position however the moves to it were ordered, so the positions below a continued analysis's root keep what earlier analyses found about them through other lines too, and it does not return what a new engine returns at the same `maxNodes`; through 0.20.0, which searched a tree, it did on one thread, apart from `completedDepth` and `selectiveDepth`. A continued analysis reports its tree after its first simulation, the first with depths to report. A position the tree does not hold, such as an earlier one, starts a new tree, and so does every analysis after `reset()`. Through 0.12.0 each analysis started a new tree.
- `hashMb` is the most memory the tree takes, 64 MiB by default, all of it rather than a power of two (`engine.info.hashMb` rounds up to whole MiB what it holds). With the net a sixteenth of it is a table that finds a position's node and the rest holds the nodes, 64 bytes each, and their moves, 32 bytes each; a simulation adds a position and all its moves at once, about 1.5 KB early in the game, so 64 MiB holds about 40,000 of them (and at most 340,787 positions) and fills within a tenth of a second; then the search takes the moves of its least visited positions, freeing at least half of it, and goes on, so a long analysis keeps improving ([mcts.md](mcts.md#memory)). Through 0.20.0 a node took 32 bytes and 64 MiB held 2,097,152. A search that never fills its tree is not pruned. While it prunes it takes 3/512 more memory, which the engine sets aside with the tree.

Simulations a second with the built-in net on the development machine, after `d4 c3` and after 10 stones (`a1 g7 d4 b6 f2 c3 e5 d2 d6 b4`), as the median of 9 searches of 1,000 ms (11 in Chromium and WebKit), each on a new engine in a Worker of an isolated page (Firefox a Mozilla build, two sessions), with 0.19.0's package:

| | Chromium 151 | Firefox 153 | WebKit 26.5 | Node 24 | native release build |
|---|---:|---:|---:|---:|---:|
| after `d4 c3` | 0.58M (0.69) | 0.60M (0.70) | 0.58M (0.69) | 0.59M (0.70) | 0.85M |
| after 10 stones | 0.71M (0.66) | 0.73M (0.67) | 0.72M (0.66) | 0.73M (0.67) | 1.08M |

In parentheses against the native engine with a tree of the same size (`--tree-mb 64`). `mcts4/g000`'s policy takes longer to compute than `mcts2/g000`'s, so its search runs 0.80 of that net's simulations after `d4 c3` and 0.95 to 0.99 after 10 stones. `mcts2/g000`, the built-in net through 0.18.0, given as `net` ran 0.73M to 0.76M in the same runs, as fast as in 0.18.0 in Firefox, WebKit, and Node and 0.4% slower in Chromium ([research log](research-log.md), 2026-12-15). 0.17.0 ran it at 0.33M to 0.39M in the browsers, 0.62 to 0.74 of its native engine's 0.51M and 0.54M; most of what the browsers gained in 0.17.1 came from keeping the search's loop out of one very large function, which they optimized only late in a search ([research log](research-log.md), 2026-12-13). The net's search runs fewer simulations than random playouts, which ran 1.31M to 1.36M after `d4 c3` in the four, 0.78 to 0.81 of the native engine's 1.68M. Four threads with the built-in net ran 1.39M and 1.66M in Chromium and 1.28M and 1.57M in WebKit, 2.2 to 2.4 times one thread, and with `mcts2/g000` 1.54M and 1.64M in Chromium and 1.45M to 1.51M in WebKit. Before 0.17.1 the threads read the tree's counts with WebAssembly's atomic loads, which WebKit before its change of 2026-10-20 compiles as writes, and 0.17.0's four threads ran 0.50M and 0.49M in WebKit, 1.5 times its one thread ([mcts.md](mcts.md#threads)).

### MCTS nets

The package ships MCTS's nets as it ships minimax's, as `nets/<run>-<generation>.poe2net`, which `package.json` exports, and lists them in `mctsNets`, strongest first: each won its gate against the next, and the last against MCTS with random playouts (`"playouts"`). An entry has the fields of an entry of `nets` ([Nets](#nets)), and its `gate` is its row in `models/mcts-index.csv`.

```ts
import createEngine, { mctsNets } from "@poe2/engine-wasm";
import netUrl from "@poe2/engine-wasm/nets/mcts2-g000.poe2net?url";

const chosen = mctsNets.find((net) => net.name === "mcts2/g000");
const engine = await createEngine({ wasmUrl, search: "mcts", net: await (await fetch(netUrl)).arrayBuffer() });
console.log(engine.info.net.sha256 === chosen.sha256); // true
```

| Net | Design | Its gate, at 100 ms a move |
|---|---|---|
| `mcts12/g000`, built in | `mcts-v5` | 51.6% against `mcts9/g000`, 500 games, `holdout-v3` at 7 points |
| `mcts9/g000` | `mcts-v4` | 52.5% against `mcts5/g002`, 376 games, `holdout-v3` at 7 points |
| `mcts5/g002` | `mcts-v3` | 51.0% against `mcts5/g001`, 1,014 games, `holdout-v3` at 7 points |
| `mcts5/g001` | `mcts-v3` | 51.4% against `mcts5/g000`, 696 games, `holdout-v3` at 7 points |
| `mcts5/g000` | `mcts-v3` | 56.2% against `mcts4/g000`, 226 games, `holdout-v3` at 7 points |
| `mcts4/g000` | `mcts-v2` | 58.3% against `mcts2/g000`, 264 games, `holdout-v3` at 7 points |
| `mcts2/g000` | `mcts-v1` | 75.0% against random playouts, 108 games, `holdout-v2` at 5.5 points |

`net` with `search: "mcts"` is a file of MCTS's designs, which `engine.info.designs` lists (`mcts-v0`, `mcts-v1`, `mcts-v2`, `mcts-v3`, `mcts-v4`, `mcts-v5`), checked as the native `poe2_mcts --net` checks it; a minimax net there is a `NetLoadError` (`net design "pattern-gain-v2" is not supported by this engine (supported: mcts-v0, mcts-v1, mcts-v2, mcts-v3, mcts-v4, mcts-v5)`), and so is an MCTS net given to minimax. Through 0.16.0 `net` with `search: "mcts"` was a `TypeError`. A file of `mcts-v1` is 11 KB, one of `mcts-v2` 61 KB, one of `mcts-v3` 128 KB, one of `mcts-v4` 252 KB and one of `mcts-v5` 253 KB. The smoke test loads every listed MCTS net, checks it against its entry, and requires one search with each, on one thread to 20,000 visits, to be what `poe2_mcts --net` returns with the same file, plus one search each with the `mcts-v3`, `mcts-v4` and `mcts-v5` reference nets (2,000 visits) exercising their WebAssembly SIMD paths. The list is `wasm/mcts-nets.csv`, which a test checks against the net files, `models/mcts-index.csv`, and the built-in MCTS net, and to which `poe2-train handoff --apply` adds each MCTS net it installs as the built-in one ([mcts-training.md](mcts-training.md#promotion)).

### Random playouts

`createEngine({ search: "mcts", evaluator: "random-playouts" })` searches as `search: "mcts"` did through 0.16.0, and returns what it returned: the native `poe2_mcts` with `--selection ucb1 --value playout`, its default settings through 0.16.0, UCB1 with an exploration constant of 0.5, which judges the position each simulation reaches by a game of random moves to the end. A request means what it means with the net, except:

- With `maxNodes` and against 5.5 points (`handicapHalfPoints: 11`), the request of the example above returns `e4`, the principal variation `e4 f2 c3 c1`, and a `winRate` of 0.6973 in Node, Chromium, Firefox, and WebKit, as `poe2_mcts --selection ucb1 --value playout` does with `go nodes 20000` after `position startpos handicap 11 moves d4 a1 c4`, reaching depth 3.05 and selective depth 4, and reports 30 times, the last change after 11,359 simulations. Each simulation draws its random numbers from a fixed seed and the position, so this is the same on every device.
- `winRate` is Player 1's share of the simulations' results, every one a finished game, and `drawRate` the share that drew.
- `evaluationHalfPoints` is Player 1's mean final margin of those simulations, rounded, after the handicap. Their moves after the tree are random, so this is not minimax's evaluation of the best play, and the search does not choose by it.
- `handicapHalfPoints` shifts every simulation's final margin, so it changes which games are won and so the moves the search visits.
- A continued analysis does not return what a new tree returns, since the simulations below the position drew other random numbers; stepping forward through a game, it starts with about half the simulations of the one before.
- A node takes 48 bytes, so 64 MiB holds 1,398,101, and a simulation adds one node until the tree is full.

In 0.12.0, simulations a second on the development machine, after `d4 c3` and after 10 stones, as the median of nine searches of 1,000 ms, each on a new engine in a new Worker of an isolated page (Firefox a Mozilla build, the median of three sessions):

| | Chromium 151 | Firefox 153 | WebKit 26.5 | Node 24 | native release build |
|---|---:|---:|---:|---:|---:|
| after `d4 c3` | 0.56M (0.84) | 0.54M (0.81) | 0.52M (0.78) | 0.60M (0.90) | 0.67M |
| after 10 stones | 0.60M (0.83) | 0.59M (0.82) | 0.55M (0.76) | 0.64M (0.89) | 0.72M |

In parentheses against the native engine with a tree of the same size (`--tree-mb 64`). A browser runs MCTS at a larger share of native speed than minimax, whose share is 0.69 to 0.70 ([Speed](#speed)). So a search fills a 64 MiB tree after about 2.5 seconds, and then prunes it about every 1.2 seconds.

MCTS with random playouts is much weaker than minimax with the built-in net: natively, at 100 ms a move on the shuffled `holdout-v2` book, it scored 26.6% against it in 1,000 games (95% interval 22.6% to 30.3%). Against minimax with the first net, `run1/g000`, it scored 69.0% in 200 games, and with the exploration constant of √2 it had before, it won every game against random moves and against the greedy engine and 99.5% against minimax with the `static` evaluator ([research-log.md](research-log.md), 2026-12-09 and 2026-12-11).
