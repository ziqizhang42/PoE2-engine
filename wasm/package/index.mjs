import createModule from "./poe2-engine.mjs";

const packagedWasmUrl = new URL("./poe2-engine.wasm", import.meta.url);
const packagedTableUrl = new URL("./poe2-table-5x5.bin", import.meta.url);

// A module whose one function uses WebAssembly vector instructions, among them i8x16.popcnt, which
// the standard added late. A browser without the finished vector instructions does not accept it,
// and could not compile the engine file, which has them.
const vectorInstructionsProbe = Uint8Array.of(
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15,
  253, 98, 11,
);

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

// In Node the packaged table is a file, which fetch does not read there; a URL given as a plain
// path is a file too, as it is for `wasmUrl`.
function nodeFile(url) {
  const isNode = globalThis.process?.versions?.node && globalThis.process?.type !== "renderer";
  if (!isNode) {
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

export default async function createEngine(options = {}) {
  const wasmUrl = options.wasmUrl ?? packagedWasmUrl;
  const net = options.net === undefined ? undefined : netBytes(options.net);
  const boardSizes = requestedBoardSizes(options.boardSizes);
  const hashMb = requestedHashMb(options.hashMb);
  requireVectorInstructions();
  const [module, table] = await Promise.all([
    createModule({
      locateFile(path, prefix) {
        return path.endsWith(".wasm") ? String(wasmUrl) : `${prefix}${path}`;
      },
    }),
    boardSizes.includes(5) ? tableBytes(options.tableUrl ?? packagedTableUrl) : undefined,
  ]);
  const analyzer = new module.BrowserAnalyzer({ boardSizes, net, table, hashMb });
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
  const info = frozenInfo(analyzer.info());

  return Object.freeze({
    info,
    analyze(request, options) {
      const onProgress = options?.onProgress;
      return analyzer.analyze(request, typeof onProgress === "function" ? onProgress : undefined);
    },
  });
}
