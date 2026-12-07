# @poe2/engine-wasm

Browser WebAssembly package for the PoE2 engine: the 7x7 board by search, and the 5x5 board solved.

## Use

Call the synchronous analyzer from a module Worker, reuse one engine between completed searches, and terminate the Worker to cancel an active 7x7 search.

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

`moves` is a legal history in `a1`–`g7` notation, `searchTimeMs` is a positive integer, `multiPv` accepts 1–5 and defaults to 1, and `maxDepth` accepts 1–49 for bounded tests.

Successful responses contain ranked `lines`, `completedDepth`, cumulative `nodes`, and `exact`; failures contain a structured `error`. `lines` remains in engine preference order, so do not re-sort it numerically.

`evaluationHalfPoints` is twice Player 1's final points minus Player 2's, less the handicap: positive favors Player 1, and 0 is a draw. `handicapHalfPoints` (0–1000, default 11, the game's 5.5 points) shifts every evaluation and changes no move. `exact` is true when an evaluation is the result of perfect play and false when it is the engine's estimate: always true on 5x5, and true on 7x7 when the search reached the end of the game with every move searched in full.

## Browser support

The engine uses WebAssembly's 128-bit vector instructions, which browsers have from Chrome 91, Firefox 89, and Safari 16.4 (Node from 16.4). In an older browser `createEngine` downloads nothing and rejects with an `EngineLoadError` whose `code` is `"unsupported_browser"`:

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

The 7x7 search keeps what it has searched in a table of 16 MiB, which the engine holds for as long as it lives. `hashMb`, an integer from 1 through 1024, sets the most memory the table may take; it takes the largest power of two not above it, and `engine.info.hashMb` reports the size it has (0 for an engine without the 7x7 board):

```ts
const engine = await createEngine({ wasmUrl, hashMb: 256 });
console.log(engine.info.hashMb); // 256
```

When the browser does not give the engine the memory, `createEngine` rejects with an `EngineLoadError` whose `code` is `"out_of_memory"`; a `hashMb` that is not an integer from 1 through 1024 is a `TypeError`. The 5x5 board's search takes 32 MiB whatever `hashMb` is.

## Threads

`threads`, an integer from 1 (the default), has that many threads search each 7x7 position together. They share the table, and an exact result is the same on any number of them; other results can differ from run to run. `threadSupport()` says, without downloading anything, how many an engine can have: `{ maxThreads }`, the logical processors the browser reports up to 16, or `{ maxThreads: 1, code, reason }` where threads cannot work. Asking for more gives `maxThreads`, so a site can ask without checking; `engine.info.threads` reports what the engine has, and `threads` that is not an integer from 1 is a `TypeError`.

```ts
import createEngine, { threadSupport } from "@poe2/engine-wasm";
import wasmUrl from "@poe2/engine-wasm/poe2-engine.wasm?url";
import threadsScriptUrl from "@poe2/engine-wasm/poe2-engine-threads.mjs?url";
import threadsWasmUrl from "@poe2/engine-wasm/poe2-engine-threads.wasm?url";

console.log(threadSupport()); // { maxThreads: 8 }, or { maxThreads: 1, code: "not_cross_origin_isolated", reason: "…" }
const engine = await createEngine({ wasmUrl, threadsScriptUrl, threadsWasmUrl, threads: 4 });
console.log(engine.info.threads); // 4
```

With one thread the engine is `poe2-engine.wasm` and analyzes as before. With more it is `poe2-engine-threads.mjs` and `poe2-engine-threads.wasm`, and each thread after the first is a Worker running that script, which needs a cross-origin isolated page. Send these headers on every response of the site, `304 Not Modified` included:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

- The site's own Worker script and `poe2-engine-threads.mjs` need `Cross-Origin-Embedder-Policy` too, and the script must come from the page's origin. When the browser refuses the engine's Workers, `createEngine` rejects with an `EngineLoadError` whose `code` is `"threads_failed"`; an engine with one thread can still be created. Safari refuses them when a `304 Not Modified` response lacks the header, even if the cached response had it.
- `Cross-Origin-Embedder-Policy: credentialless` isolates the page in Chrome and Firefox but not in Safari.
- Under these headers the page loads images, scripts, and frames from other origins only when they send `Cross-Origin-Resource-Policy` or are requested with CORS, and it cannot reach windows of other origins it opens (sign-in and payment pop-ups).
- Call `analyze` from a module Worker. The threads start with each search and end before `analyze` returns, so it can be called many times in a row. The engine and its Workers last as long as the Worker that created it: create one engine per Worker and terminate that Worker to stop a search or free the threads.
- An engine with more than one thread analyzes one position at a time: `analyze` called from `onProgress` returns `invalid_request`.
- In Vite, send the headers from `server.headers` and `preview.headers` and name the files with `?url` imports as above. Vite's preview server sends 304 responses without the headers.

## The 5x5 board

The 5x5 board is solved: every evaluation on it is exact. An engine analyzes the board sizes it was created with, `[7]` by default:

```ts
import createEngine, { supportedBoardSizes } from "@poe2/engine-wasm";
import wasmUrl from "@poe2/engine-wasm/poe2-engine.wasm?url";
import tableUrl from "@poe2/engine-wasm/poe2-table-5x5.bin?url";

const engine = await createEngine({ wasmUrl, tableUrl, boardSizes: [5] });
const result = engine.analyze({ moves: ["c3", "b2"], searchTimeMs: 1, boardSize: 5, multiPv: 25 });
```

With 5 in `boardSizes`, `createEngine` downloads the 2.7 MB table and unpacks it before it resolves; `engine.info.boardSizes` lists what the engine holds. On the 5x5 board `moves` is in `a1`–`e5` notation, `multiPv` accepts 1–25, `searchTimeMs` and `maxDepth` are checked and then ignored, and `onProgress` is called once, as soon as every evaluation is known: `analyze` then only carries the first line on to the end of the game. An analysis cannot be interrupted, and a new engine unpacks the table again, so let a running 5x5 analysis finish instead of terminating its Worker.

## Nets

The engine analyzes with its built-in net unless it is given the bytes of a net file:

```ts
const net = await (await fetch(netUrl)).arrayBuffer();
const engine = await createEngine({ wasmUrl, net });
console.log(engine.info.net); // { name: "run1/g000", id: "633309adb322", sha256: "…", design: "pattern-gain-v1" }
```

`net` accepts an `ArrayBuffer` or any view of one, such as a `Uint8Array`. The engine checks the file exactly as the native engine's `--net` does. When it cannot use the file, `createEngine` rejects with a `NetLoadError` whose `code` is `"invalid_net"` and whose `reason` says why, for example `net file is damaged: its integrity check does not match its contents` or `net design "pattern-gain-v9" is not supported by this engine (supported: pattern-gain-v1, pattern-gain-v2)`; it rejects with a `TypeError` when `net` is not binary data. `engine.info` reports `engineVersion`, `apiVersion`, the net `designs` the engine supports, the `net` it analyzes with, its `boardSizes`, its table's `hashMb`, its `threads`, and `maxThreads`.

Build and installation instructions are in `docs/wasm.md` in the source repository.
