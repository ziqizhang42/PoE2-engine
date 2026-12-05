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

## Two engine files

The package holds the engine twice, and both files give the same analyses: `poe2-engine.wasm`, which every browser with WebAssembly can run, and `poe2-engine-simd.wasm`, which uses WebAssembly's 128-bit vector instructions. Browsers have those from Chrome 91, Firefox 89, and Safari 16.4. Name the second file as `simdWasmUrl`:

```ts
import createEngine from "@poe2/engine-wasm";
import wasmUrl from "@poe2/engine-wasm/poe2-engine.wasm?url";
import simdWasmUrl from "@poe2/engine-wasm/poe2-engine-simd.wasm?url";

const engine = await createEngine({ wasmUrl, simdWasmUrl });
console.log(engine.info.simd); // true when the vector file runs
```

Where the browser has the instructions, the engine downloads and runs the vector file; elsewhere it runs the plain file, the one `wasmUrl` names or the packaged one. Without `simdWasmUrl` it always runs the plain file, as in 0.7.0. `engine.info.simd` says which file runs.

The vector file searches faster with a `pattern-gain-v2` net, such as the built-in `run2/g000`: 4.7 to 4.9 million positions a second where the plain file searches 2.8 to 3.1 million (measured in Chromium 151, WebKit 26.5, and Node 24 on one machine). That is 0.84 to 0.91 of what a `pattern-gain-v1` net searches, instead of 0.52 to 0.55. With a `pattern-gain-v1` net both files search equally fast.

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

`net` accepts an `ArrayBuffer` or any view of one, such as a `Uint8Array`. The engine checks the file exactly as the native engine's `--net` does. When it cannot use the file, `createEngine` rejects with a `NetLoadError` whose `code` is `"invalid_net"` and whose `reason` says why, for example `net file is damaged: its integrity check does not match its contents` or `net design "pattern-gain-v9" is not supported by this engine (supported: pattern-gain-v1, pattern-gain-v2)`; it rejects with a `TypeError` when `net` is not binary data. `engine.info` reports `engineVersion`, `apiVersion`, the net `designs` the engine supports, the `net` it analyzes with, its `boardSizes`, and `simd`.

Build and installation instructions are in `docs/wasm.md` in the source repository.
