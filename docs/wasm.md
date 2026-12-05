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

## Engine files

The package holds the engine twice. `poe2-engine.wasm` has no vector instructions, so every browser with WebAssembly can run it. `poe2-engine-simd.wasm` computes the layer of a `pattern-gain-v2` net ([nets.md](nets.md#the-layer-of-pattern-gain-v2)) with WebAssembly's 128-bit vector instructions, which browsers have from Chrome 91, Firefox 89, and Safari 16.4. Everything else in the two files is the same code, and they give the same analyses, node counts and progress reports included.

```ts
import createEngine from "@poe2/engine-wasm";
import wasmUrl from "@poe2/engine-wasm/poe2-engine.wasm?url";
import simdWasmUrl from "@poe2/engine-wasm/poe2-engine-simd.wasm?url";

const engine = await createEngine({ wasmUrl, simdWasmUrl });
```

With `simdWasmUrl`, `createEngine` first asks the browser whether it accepts a 31-byte module that uses a vector instruction (`WebAssembly.validate`, which downloads nothing). If it does, the engine downloads and runs the vector file; if not, the plain file that `wasmUrl` names, or the packaged one. Without `simdWasmUrl` it runs the plain file and tests nothing, as in 0.7.0. When the chosen file cannot be downloaded, `createEngine` rejects; it does not try the other file. `engine.info.simd` is true when the vector file runs; the compiled engine reports it, not the test.

Positions searched in 1,000 ms after `d4 c3`, median of seven searches, each on a new engine, in a Worker on the development machine ([research-log.md](research-log.md), 2026-12-05, has a second position and Node):

| Package | Net | Chromium 151 | WebKit 26.5 |
|---|---|---:|---:|
| 0.4.0 | built-in `run1/g002` | 5.51M | 5.88M |
| 0.7.0 | built-in `run2/g000` | 3.09M (0.56) | 3.09M (0.53) |
| plain file | built-in `run2/g000` | 3.05M (0.55) | 3.10M (0.53) |
| vector file | built-in `run2/g000` | 4.91M (0.89) | 4.94M (0.84) |
| vector file | `run1/g002` given as `net` | 5.56M (1.01) | 5.80M (0.99) |

Both files are linked from the same sources to the same JavaScript glue, `poe2-engine.mjs`, which the package ships once; the build compares the two glue files and stops if they differ. The vector file is the same build with `-msimd128 -msse4.1` for `engines/minimax/src/gain_layer.cpp` only: the layer's 128-bit code is written as x86 SSE4.1 and Emscripten turns it into WebAssembly's instructions. The tests disassemble both files (`llvm-objdump` from the SDK): the plain file must have no vector instruction and the vector file must have some. The smoke test runs both on fixed-depth searches with a net of each design and requires identical answers.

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

`net` accepts an `ArrayBuffer` or any view of one, such as a `Uint8Array`. The engine checks the file exactly as the native engine's `--net` does. When it cannot use the file, `createEngine` rejects with a `NetLoadError` whose `code` is `"invalid_net"` and whose `reason` says why, for example `net file is damaged: its integrity check does not match its contents` or `net design "pattern-gain-v9" is not supported by this engine (supported: pattern-gain-v1, pattern-gain-v2)`; it rejects with a `TypeError` when `net` is not binary data. `engine.info` reports `engineVersion`, `apiVersion`, the net `designs` the engine supports, the `net` it analyzes with, its `boardSizes`, and `simd`, whether the vector file runs.

See [nets.md](nets.md) for the file format and the built-in net.
