import createModule from "./poe2-engine.mjs";

const packagedWasmUrl = new URL("./poe2-engine.wasm", import.meta.url);
const packagedTableUrl = new URL("./poe2-table-5x5.bin", import.meta.url);
// The engine file that searches on several threads, which the package may be built without.
const threadedEngineFiles = @POE2_WASM_THREADED_ENGINE_FILES@;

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

// Each thread is a Worker with its own instance of the engine, and the search gains less from
// each thread it adds.
const largestThreads = 16;

export const supportedBoardSizes = Object.freeze([5, 7]);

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

const largestHashMb = 1024;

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

function isNode() {
  return Boolean(globalThis.process?.versions?.node) && globalThis.process?.type !== "renderer";
}

function noThreads(code, reason) {
  return Object.freeze({ maxThreads: 1, code, reason });
}

function canCreateSharedMemory() {
  try {
    return new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true }).buffer instanceof
      SharedArrayBuffer;
  } catch {
    return false;
  }
}

/**
 * How many threads an engine created here can search with, and when it is one, why.
 */
export function threadSupport() {
  if (threadedEngineFiles === undefined) {
    return noThreads("no_threaded_file", "this package was built without the engine file that searches on threads");
  }
  if (globalThis.crossOriginIsolated === false) {
    return noThreads(
      "not_cross_origin_isolated",
      "the page is not cross-origin isolated: it and its workers need the response headers Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp",
    );
  }
  if (typeof SharedArrayBuffer !== "function" || !canCreateSharedMemory()) {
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
function createWatchingWorkers(createThreaded, module, scriptUrl) {
  const BrowserWorker = globalThis.Worker;
  if (isNode() || typeof BrowserWorker !== "function") {
    return createThreaded(module);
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
    created = createThreaded(module);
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

// The Workers of the threads load the engine file's script from the URL it was imported from,
// which a bundler may have renamed.
async function createThreadedModule(options, helpers) {
  const scriptUrl = String(options.threadsScriptUrl ?? threadedEngineFiles.script);
  let createThreaded;
  try {
    ({ default: createThreaded } = await import(
      /* @vite-ignore */ /* webpackIgnore: true */ scriptUrl
    ));
  } catch (error) {
    throw threadsFailed(`${scriptUrl} could not be imported (${error.message})`);
  }
  const module = {
    locateFile: wasmLocator(options.threadsWasmUrl ?? threadedEngineFiles.wasm),
    poe2HelperThreads: helpers,
  };
  if (!isNode()) {
    module.mainScriptUrlOrBlob = scriptUrl;
  } else if (options.threadsScriptUrl !== undefined) {
    const file = nodeFile(scriptUrl);
    const { fileURLToPath } = await import("node:url");
    module.mainScriptUrlOrBlob = file instanceof URL ? fileURLToPath(file) : file;
  }
  return createWatchingWorkers(createThreaded, module, scriptUrl);
}

export default async function createEngine(options = {}) {
  const wasmUrl = options.wasmUrl ?? packagedWasmUrl;
  const net = options.net === undefined ? undefined : netBytes(options.net);
  const boardSizes = requestedBoardSizes(options.boardSizes);
  const hashMb = requestedHashMb(options.hashMb);
  const askedThreads = requestedThreads(options.threads);
  requireVectorInstructions();
  const support = threadSupport();
  const threads = boardSizes.includes(7) ? Math.min(askedThreads, support.maxThreads) : 1;
  const [module, table] = await Promise.all([
    threads > 1
      ? createThreadedModule(options, threads - 1)
      : createModule({ locateFile: wasmLocator(wasmUrl) }),
    boardSizes.includes(5) ? tableBytes(options.tableUrl ?? packagedTableUrl) : undefined,
  ]);
  const analyzer = new module.BrowserAnalyzer({ boardSizes, net, table, hashMb, threads });
  const netError = analyzer.netError();
  const tableError = analyzer.tableError();
  const memoryError = analyzer.memoryError();
  if (netError !== "" || tableError !== "" || memoryError !== "") {
    analyzer.delete();
    if (memoryError !== "") {
      throw new EngineLoadError(memoryError, "out_of_memory");
    }
    throw netError !== ""
      ? new NetLoadError(netError)
      : new TableLoadError("invalid_table", tableError);
  }
  const info = frozenInfo({ ...analyzer.info(), maxThreads: support.maxThreads });

  return Object.freeze({
    info,
    analyze(request, options) {
      const onProgress = options?.onProgress;
      return analyzer.analyze(request, typeof onProgress === "function" ? onProgress : undefined);
    },
  });
}
