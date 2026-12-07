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

`analyze()` is synchronous, so call it from a module Worker, reuse the engine between completed searches, and terminate the Worker to cancel an active 7x7 search.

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

`moves` is a legal history in `a1`–`g7` notation, `searchTimeMs` is a positive integer, `multiPv` accepts 1–5 and defaults to 1, and `maxDepth` accepts 1–49 for bounded tests.

Successful responses contain `lines`, `completedDepth`, cumulative `nodes`, and `exact`; failures contain a structured `error`. `lines` remains in engine preference order, so do not re-sort it numerically. A line is one group of moves that turn or mirror into each other in the position, all listed in `equivalentMoves`.

`onProgress` is called after each completed depth. A timed search that reaches the end of the game searches its last depth twice, the second time with every move in full, and reports that depth both times.

## Table size

The 7x7 search keeps what it has searched in a transposition table, which the engine makes when it is created and holds for as long as it lives. `createEngine({ hashMb })` sets the most memory it may take, an integer from 1 through 1024 MiB, 16 by default; the table takes the largest power of two not above it, as the native engine's `--hash-mb` does, and `engine.info.hashMb` reports the size it has, 0 for an engine without the 7x7 board. The 5x5 board's search takes 32 MiB whatever `hashMb` is. A `hashMb` that is not an integer from 1 through 1024 is a `TypeError`, as for the other options.

The engine file's memory starts at 32 MiB and grows to at most 2 GiB, so a 1024 MiB table fits with both boards. A browser can refuse to grow it, on a phone for example, and a failed allocation would stop the module, so the engine first grows its memory to hold its tables. When the browser refuses, `createEngine` rejects with an `EngineLoadError` whose `code` is `"out_of_memory"` and whose `reason` names the memory the tables need; another engine with a smaller `hashMb` can then be created. The smoke test shows this in Node limited to 512 MiB a module (`--wasm-max-mem-pages=8192`), where a 1024 MiB table is refused and a 256 MiB one works.

## Browser support

The engine file, `poe2-engine.wasm`, computes the layer of a `pattern-gain-v2` net ([nets.md](nets.md#the-layer-of-pattern-gain-v2)) with WebAssembly's 128-bit vector instructions. Browsers have them from Chrome 91, Firefox 89, and Safari 16.4, and Node from 16.4; an older browser cannot compile the file. So `createEngine` first asks whether the browser accepts a 31-byte module that uses a vector instruction (`WebAssembly.validate`, which downloads nothing). Where it does not, `createEngine` rejects with an `EngineLoadError` whose `code` is `"unsupported_browser"`, before it downloads the engine file or the 5x5 table. (The other code of an `EngineLoadError`, `"out_of_memory"`, is about the [table size](#table-size).) Through 0.7.0 the engine file had no vector instructions and ran in every browser with WebAssembly.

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

Only `engines/minimax/src/gain_layer.cpp` is compiled for the instructions, with `-msimd128 -msse4.1`: the layer's 128-bit code is written as x86 SSE4.1, and Emscripten turns it into WebAssembly's instructions. The JavaScript glue, `poe2-engine.mjs`, is the same file as in 0.7.0. Analyses are the same with either kind of layer code, so two tests guard the vector code. One disassembles the engine file (`llvm-objdump` from the SDK) and fails if it has no vector instruction. The smoke test requires one search with a layer net to give the native engine's move, evaluation, and node count.

## Evaluations and handicaps

`evaluationHalfPoints` is twice Player 1's final points minus Player 2's, less the handicap: positive favors Player 1, and 0 is a draw. `handicapHalfPoints` is what Player 2 starts with, an integer from 0 through 1000. It defaults to 11, the game's 5.5 points, on every board. The engine ranks moves by points, so a handicap shifts every evaluation by the same amount and changes no move, no order of lines, and no node count.

`exact` is on the result and on every line. It is true when the evaluation is the result of perfect play and false when it is the engine's estimate. On the 5x5 board it is always true. On the 7x7 board it is true when the search reached the end of the game with every move searched in full: of the two reports of a timed search's last depth, the first is an estimate and the second is exact, and a search stopped by `maxDepth` before the end of the game is an estimate.

## Board sizes

The package analyzes the 7x7 board by search and the 5x5 board exactly ([solved-boards.md](solved-boards.md)). `supportedBoardSizes` is `[5, 7]` and can be read without creating an engine. An engine analyzes the sizes it was created with:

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

`boardSizes` defaults to `[7]`, which downloads nothing more than before. With 5, `createEngine` downloads the table of the 5x5 board (`poe2-table-5x5.bin`, 2.7 MB, next to the `.wasm` file unless `tableUrl` names it) and unpacks it before it resolves. `engine.info.boardSizes` lists what the engine holds, and a request for another size returns the error `unsupported_board_size`. An engine created with `[5]` takes no memory for the 7x7 search. When the table cannot be downloaded or is not a table this engine can use, `createEngine` rejects with a `TableLoadError` whose `code` is `"table_unavailable"` or `"invalid_table"` and whose `reason` says why.

A request names its board with `boardSize`, 7 by default. On the 5x5 board:

- `moves` is in `a1`–`e5` notation and `multiPv` accepts 1–25. Asking for more lines than the position has groups of moves returns them all, so 25 lines always cover every legal move.
- There is no time limit. `searchTimeMs` and `maxDepth` are checked as on the 7x7 board and then ignored.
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

`net` accepts an `ArrayBuffer` or any view of one, such as a `Uint8Array`. The engine checks the file exactly as the native engine's `--net` does. When it cannot use the file, `createEngine` rejects with a `NetLoadError` whose `code` is `"invalid_net"` and whose `reason` says why, for example `net file is damaged: its integrity check does not match its contents` or `net design "pattern-gain-v9" is not supported by this engine (supported: pattern-gain-v1, pattern-gain-v2)`; it rejects with a `TypeError` when `net` is not binary data. `engine.info` reports `engineVersion`, `apiVersion`, the net `designs` the engine supports, the `net` it analyzes with, and its `boardSizes`.

See [nets.md](nets.md) for the file format and the built-in net.
