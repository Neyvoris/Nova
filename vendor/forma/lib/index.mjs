/**
 * forma-3d — Zero-dependency universal WebAssembly API for Forma
 * (Node.js, Bun, Deno, Cloudflare Workers, Vercel/Netlify Edge, Fastly, and browsers).
 *
 * Contains zero top-level Node.js built-in imports so it can also be loaded in
 * edge/browser runtimes by passing a WebAssembly.Module, Response, Uint8Array, or URL.
 */

import { _setDefaultFileLoader } from "./edge.mjs";

export {
  FormaEngine,
  FormaSession,
  loadForma,
  evalPipe,
  exportMesh,
  renderPng,
  drawSvg,
  getSpec,
  getSpecTopic,
} from "./edge.mjs";

async function readLocalWasm(source) {
  const target = source ?? new URL("../wasm/forma.wasm", import.meta.url);
  if (typeof Bun !== "undefined" && typeof Bun.file === "function") {
    return new Uint8Array(await Bun.file(target).arrayBuffer());
  }
  if (typeof Deno !== "undefined" && typeof Deno.readFile === "function") {
    return Deno.readFile(target);
  }
  if (typeof process !== "undefined" && process.versions?.node) {
    // Dynamic specifier avoids static bundler resolution errors on edge/browser targets.
    const fsModule = "node:" + "fs/promises";
    const { readFile } = await import(fsModule);
    return readFile(target);
  }
  return null;
}

_setDefaultFileLoader(readLocalWasm);
