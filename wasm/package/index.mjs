import createPoe2EngineModule from "./poe2-engine.mjs";

export { mctsNets, nets } from "./nets.mjs";

const packagedScriptUrl = new URL("./poe2-engine.mjs", import.meta.url);
const packagedWasmUrl = new URL("./poe2-engine.wasm", import.meta.url);
const packagedTableUrl = new URL("./poe2-table-5x5.bin", import.meta.url);

// A module whose one function uses WebAssembly vector instructions, among them i8x16.popcnt, which
// the standard added late. A browser without the finished vector instructions does not accept it,
// and could not compile the engine file, which has them.
const vectorInstructionsProbe = Uint8Array.of(
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15,
  253, 98, 11,
);

// A module with a shared memory and one atomic instruction, which only a WebAssembly with threads
// accepts.
const threadsProbe = Uint8Array.of(
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 127, 3, 2, 1, 0, 5, 4, 1, 3, 1, 1, 10, 10, 1, 8,
  0, 65, 0, 254, 16, 2, 0, 11,
);

// The native engine's limit (minimax::kMaximumSearchThreads).
const largestThreads = 256;

const mebibyte = 2 ** 20;
const wasmPageBytes = 2 ** 16;
const defaultHashMb = 64;
// The 5x5 board's search table (AnalyzerOptions::solved_search_bytes).
const solvedSearchMb = 32;
// The memory the engine's options need besides its search tables, with room to spare: the engine's
// data, the calling thread's 1 MiB stack, a net, the 3x3 board's table (2 KB unpacked), and what
// searches allocate (3 MiB measured); with the 5x5 board, its table unpacked (12 MB) and the copies
// of the file it is unpacked from (26 MiB measured); and for each helper thread, its 1 MiB stack and
// what its search allocates (1.07 MiB measured over 15 helpers).
const baseMemoryBytes = 16 * mebibyte;
const solvedBoardMemoryBytes = 32 * mebibyte;
const helperThreadMemoryBytes = 2 * mebibyte;
// While MCTS prunes a full tree, it marks the nodes it keeps: 12 bytes for every 64 nodes, of 48
// bytes with random playouts (detail::KeptNodes), and with PUCT of a graph that takes about 200 bytes
// a node with its edges and table (NodeMarks). The share allows for nodes of 32 bytes.
const mctsPruningShare = 12 / (64 * 32);

export const supportedBoardSizes = Object.freeze([3, 5, 7]);

// What Player 2 starts with on each board when a request does not say, as the engine's
// default_handicap_half_points gives it: on a solved board twice the value of the empty board, so
// that perfect play draws, and on the 7x7 board the game's 7 points, the best estimate of its
// value.
export const defaultHandicapHalfPoints = Object.freeze({ 3: 14, 5: 16, 7: 14 });

export class EngineLoadError extends Error {
  constructor(reason, code = "unsupported_browser") {
    super(`could not load the engine: ${reason}`);
    this.name = "EngineLoadError";
    this.code = code;
    this.reason = reason;
  }
}

export class NetLoadError extends Error {
  constructor(reason) {
    super(`could not load net: ${reason}`);
    this.name = "NetLoadError";
    this.code = "invalid_net";
    this.reason = reason;
  }
}

export class TableLoadError extends Error {
  constructor(code, reason) {
    super(`could not load the 5x5 table: ${reason}`);
    this.name = "TableLoadError";
    this.code = code;
    this.reason = reason;
  }
}

function netBytes(net) {
  if (net instanceof ArrayBuffer) {
    return new Uint8Array(net);
  }
  if (ArrayBuffer.isView(net)) {
    return new Uint8Array(net.buffer, net.byteOffset, net.byteLength);
  }
  throw new TypeError("net must be an ArrayBuffer or a view of one holding a net file");
}

function requestedBoardSizes(boardSizes) {
  if (boardSizes === undefined) {
    return [7];
  }
  const valid =
    Array.isArray(boardSizes) &&
    boardSizes.length > 0 &&
    boardSizes.every((size) => supportedBoardSizes.includes(size));
  if (!valid) {
    throw new TypeError(
      `boardSizes must be a non-empty array of supported board sizes (${supportedBoardSizes.join(", ")})`,
    );
  }
  return supportedBoardSizes.filter((size) => boardSizes.includes(size));
}

const largestHashMb = 2048;

function requestedHashMb(hashMb) {
  if (hashMb === undefined) {
    return undefined;
  }
  if (!Number.isInteger(hashMb) || hashMb < 1 || hashMb > largestHashMb) {
    throw new TypeError(`hashMb must be an integer from 1 through ${largestHashMb}`);
  }
  return hashMb;
}

function requestedThreads(threads) {
  if (threads === undefined) {
    return 1;
  }
  if (!Number.isSafeInteger(threads) || threads < 1) {
    throw new TypeError("threads must be an integer from 1");
  }
  return threads;
}

export const supportedSearches = Object.freeze(["minimax", "mcts"]);

function requestedSearch(search) {
  if (search === undefined) {
    return "minimax";
  }
  if (!supportedSearches.includes(search)) {
    throw new TypeError(`search must be one of ${supportedSearches.map((name) => `"${name}"`).join(", ")}`);
  }
  return search;
}

export const supportedEvaluators = Object.freeze(["pattern-gain", "two-ply-closure"]);
export const supportedMctsEvaluators = Object.freeze(["policy-value", "random-playouts"]);

// Each search's evaluators, its default first, and the one that reads no net last.
function requestedEvaluator(evaluator, search, net) {
  const supported = search === "mcts" ? supportedMctsEvaluators : supportedEvaluators;
  if (evaluator === undefined) {
    return supported[0];
  }
  if (!supported.includes(evaluator)) {
    const names = supported.map((name) => `"${name}"`).join(", ");
    throw new TypeError(
      search === "mcts"
        ? `evaluator must be one of ${names} with search "mcts"`
        : `evaluator must be one of ${names}`,
    );
  }
  if (evaluator === supported.at(-1) && net !== undefined) {
    throw new TypeError(`net cannot be given with evaluator "${evaluator}", which reads no net`);
  }
  return evaluator;
}

function isNode() {
  return Boolean(globalThis.process?.versions?.node) && globalThis.process?.type !== "renderer";
}

function noThreads(code, reason) {
  return Object.freeze({ maxThreads: 1, code, reason });
}

// Whether WebAssembly makes a shared memory here. Its buffer is a SharedArrayBuffer even where the
// page cannot name that class, and a WebAssembly without threads ignores `shared`.
function makesSharedMemory() {
  try {
    const memory = new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true });
    return Object.prototype.toString.call(memory.buffer) === "[object SharedArrayBuffer]";
  } catch {
    return false;
  }
}

/**
 * How many threads an engine created here can search with, and when it is one, why.
 */
export function threadSupport() {
  if (globalThis.crossOriginIsolated === false) {
    return noThreads(
      "not_cross_origin_isolated",
      "the page is not cross-origin isolated: it and its workers need the response headers Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp",
    );
  }
  if (typeof SharedArrayBuffer !== "function" || !makesSharedMemory()) {
    return noThreads("no_shared_memory", "this browser does not share memory between workers (SharedArrayBuffer)");
  }
  if (!WebAssembly.validate(threadsProbe)) {
    return noThreads("no_webassembly_threads", "this browser's WebAssembly has no threads (shared memory and atomic instructions)");
  }
  if (!isNode() && typeof Worker !== "function") {
    return noThreads("no_workers", "workers cannot be started here, as the engine's threads need");
  }
  const processors = globalThis.navigator?.hardwareConcurrency ?? 1;
  if (!(processors >= 2)) {
    return noThreads("one_processor", "the browser reports one logical processor");
  }
  return Object.freeze({ maxThreads: Math.min(processors, largestThreads) });
}

// In Node the packaged table is a file, which fetch does not read there; a URL given as a plain
// path is a file too, as it is for `wasmUrl`.
function nodeFile(url) {
  if (!isNode()) {
    return undefined;
  }
  const text = String(url);
  if (text.startsWith("file:")) {
    return new URL(text);
  }
  return /^[a-z][a-z0-9+.-]+:/i.test(text) ? undefined : text;
}

async function readUrl(url) {
  const file = nodeFile(url);
  if (file !== undefined) {
    const { readFile } = await import("node:fs/promises");
    return new Uint8Array(await readFile(file));
  }
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}`);
  }
  return new Uint8Array(await response.arrayBuffer());
}

async function tableBytes(tableUrl) {
  try {
    return await readUrl(tableUrl);
  } catch (error) {
    // A data: URL can be the whole table.
    const name = String(tableUrl).slice(0, 200);
    throw new TableLoadError("table_unavailable", `${name} could not be read (${error.message})`);
  }
}

function frozenInfo(info) {
  return Object.freeze({
    ...info,
    designs: Object.freeze([...info.designs]),
    net: Object.freeze({ ...info.net }),
    boardSizes: Object.freeze([...info.boardSizes]),
  });
}

// Asked before anything is downloaded, so that the caller gets a reason instead of the compile
// error the engine file would end in.
function requireVectorInstructions() {
  if (!WebAssembly.validate(vectorInstructionsProbe)) {
    throw new EngineLoadError(
      "WebAssembly's 128-bit vector instructions are missing here; Chrome 91, Firefox 89, Safari 16.4, Node 16.4, and later versions have them",
    );
  }
}

// The search tables, which the engine reports when the memory cannot hold them. Minimax's table
// is the largest power of two within hashMb; MCTS's tree takes hashMb.
function searchTablesMb(boardSizes, hashMb, search) {
  let fullBoardMb = 0;
  if (boardSizes.includes(7)) {
    const asked = hashMb ?? defaultHashMb;
    fullBoardMb = search === "mcts" ? asked : 2 ** Math.floor(Math.log2(asked));
  }
  return fullBoardMb + (boardSizes.includes(5) ? solvedSearchMb : 0);
}

function outOfMemory(tablesMb) {
  return new EngineLoadError(
    `the engine's tables need ${tablesMb} MiB, more memory than it could get`,
    "out_of_memory",
  );
}

// A shared memory cannot move, so a browser sets aside its largest size when it is made: the
// memory is made as large as these options need, not as large as the engine file allows. It starts
// at that size and never grows, because Emscripten grows a memory by at least 5% of its size, room
// that a memory sized to a table of 1024 MiB does not have. A page is taken from the system only
// when the engine first writes it.
function engineMemory(boardSizes, hashMb, threads, search) {
  if (!makesSharedMemory()) {
    throw new EngineLoadError("this browser's WebAssembly cannot make a shared memory, which the engine runs in");
  }
  const tablesMb = searchTablesMb(boardSizes, hashMb, search);
  const mctsTreeMb = search === "mcts" && boardSizes.includes(7) ? (hashMb ?? defaultHashMb) : 0;
  const bytes =
    baseMemoryBytes +
    tablesMb * mebibyte +
    Math.ceil(mctsTreeMb * mebibyte * mctsPruningShare) +
    (boardSizes.includes(5) ? solvedBoardMemoryBytes : 0) +
    (threads - 1) * helperThreadMemoryBytes;
  const maximum = Math.ceil(bytes / wasmPageBytes);
  try {
    return new WebAssembly.Memory({ initial: maximum, maximum, shared: true });
  } catch {
    throw outOfMemory(tablesMb);
  }
}

function wasmLocator(wasmUrl) {
  return (path, prefix) => (path.endsWith(".wasm") ? String(wasmUrl) : `${prefix}${path}`);
}

function threadsFailed(reason) {
  return new EngineLoadError(`the engine's threads could not start: ${reason}`, "threads_failed");
}

// In a browser Emscripten makes the Workers of the threads while the engine file's factory runs,
// before its first await, and then waits for all of them to load: a Worker that the browser
// refuses to load would leave createEngine waiting forever. So each Worker made then is watched
// until the engine has loaded, and an error rejects instead.
function createWatchingWorkers(create, module, scriptUrl) {
  const BrowserWorker = globalThis.Worker;
  if (isNode() || typeof BrowserWorker !== "function") {
    return create(module);
  }
  const workers = [];
  let loading = true;
  let refuse;
  const refused = new Promise((_, reject) => {
    refuse = reject;
  });
  globalThis.Worker = class extends BrowserWorker {
    constructor(...args) {
      super(...args);
      workers.push(this);
      this.addEventListener("error", (event) => {
        if (loading) {
          event.preventDefault();
          event.stopImmediatePropagation();
          refuse(
            threadsFailed(
              `the browser did not run ${scriptUrl} in a Worker; it must come from the page's origin, and every response for it, 304 Not Modified included, needs the header Cross-Origin-Embedder-Policy (${event.message ?? "no message"})`,
            ),
          );
        }
      });
    }
  };
  let created;
  try {
    created = create(module);
  } finally {
    globalThis.Worker = BrowserWorker;
  }
  return Promise.race([created, refused]).then(
    (loaded) => {
      loading = false;
      return loaded;
    },
    (error) => {
      loading = false;
      for (const worker of workers) {
        worker.terminate();
      }
      throw error instanceof EngineLoadError ? error : threadsFailed(String(error?.message ?? error));
    },
  );
}

// A bundler may put the engine file's script into a site's own script, so the Workers of the
// threads load it from its URL instead, where it stays a file of its own.
async function threadScript(scriptUrl) {
  const file = nodeFile(scriptUrl);
  if (file === undefined) {
    return isNode() ? undefined : scriptUrl;
  }
  const { fileURLToPath } = await import("node:url");
  return file instanceof URL ? fileURLToPath(file) : file;
}

async function loadModule(options, memory, helpers) {
  const module = {
    locateFile: wasmLocator(options.wasmUrl ?? packagedWasmUrl),
    wasmMemory: memory,
    poe2HelperThreads: helpers,
  };
  if (helpers === 0) {
    return createPoe2EngineModule(module);
  }
  const scriptUrl = String(options.scriptUrl ?? packagedScriptUrl);
  module.mainScriptUrlOrBlob = await threadScript(scriptUrl);
  return createWatchingWorkers(createPoe2EngineModule, module, scriptUrl);
}

export default async function createEngine(options = {}) {
  const net = options.net === undefined ? undefined : netBytes(options.net);
  const boardSizes = requestedBoardSizes(options.boardSizes);
  const hashMb = requestedHashMb(options.hashMb);
  const askedThreads = requestedThreads(options.threads);
  const search = requestedSearch(options.search);
  const evaluator = requestedEvaluator(options.evaluator, search, net);
  requireVectorInstructions();
  const support = threadSupport();
  const threads = boardSizes.includes(7) ? Math.min(askedThreads, support.maxThreads) : 1;
  const memory = engineMemory(boardSizes, hashMb, threads, search);
  const [module, table] = await Promise.all([
    loadModule(options, memory, threads - 1),
    boardSizes.includes(5) ? tableBytes(options.tableUrl ?? packagedTableUrl) : undefined,
  ]);
  let analyzer = new module.BrowserAnalyzer({
    boardSizes,
    net,
    table,
    hashMb,
    threads,
    search,
    evaluator,
  });
  const netError = analyzer.netError();
  const tableError = analyzer.tableError();
  const memoryError = analyzer.memoryError();
  if (netError !== "" || tableError !== "" || memoryError !== "") {
    analyzer.delete();
    module.PThread.terminateAllThreads();
    if (memoryError !== "") {
      throw outOfMemory(searchTablesMb(boardSizes, hashMb, search));
    }
    throw netError !== ""
      ? new NetLoadError(netError)
      : new TableLoadError("invalid_table", tableError);
  }
  const info = frozenInfo({ ...analyzer.info(), maxThreads: support.maxThreads });
  // The memory never grows, so a view of it stays valid for as long as the engine lives.
  const stopSignal = new Int32Array(memory.buffer, analyzer.stopWordAddress(), 1);

  // analyze is synchronous, so reset and dispose can only be called during an analysis from its
  // onProgress, and they wait for it to return: a JavaScript exception thrown there would leave the
  // search in the middle, with its helper threads running.
  let analyses = 0;
  let pending;
  const disposeNow = () => {
    analyzer.delete();
    analyzer = undefined;
    module.PThread.terminateAllThreads();
  };
  const runPending = () => {
    const action = pending;
    pending = undefined;
    if (action === "dispose") {
      disposeNow();
    } else if (action === "reset") {
      analyzer.reset();
    }
  };
  const disposed = () => analyzer === undefined || pending === "dispose";

  return Object.freeze({
    info,
    stopSignal,
    analyze(request, options) {
      if (disposed()) {
        return {
          ok: false,
          error: { code: "invalid_request", message: "this engine was disposed" },
          engineVersion: info.engineVersion,
          apiVersion: info.apiVersion,
        };
      }
      const onProgress = options?.onProgress;
      analyses += 1;
      try {
        return analyzer.analyze(request, typeof onProgress === "function" ? onProgress : undefined);
      } finally {
        analyses -= 1;
        if (analyses === 0) {
          runPending();
        }
      }
    },
    reset() {
      if (disposed()) {
        throw new Error("reset was called on an engine that was disposed");
      }
      if (analyses > 0) {
        pending = "reset";
      } else {
        analyzer.reset();
      }
    },
    dispose() {
      if (disposed()) {
        return;
      }
      if (analyses > 0) {
        pending = "dispose";
      } else {
        disposeNow();
      }
    },
  });
}
