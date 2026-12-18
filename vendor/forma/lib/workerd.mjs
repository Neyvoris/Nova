/**
 * forma-3d/workerd — Zero-boilerplate Cloudflare Workers entrypoint.
 *
 * Selected automatically via the `workerd` export condition in package.json.
 * Statically imports `../wasm/forma.wasm` (matching Wrangler's default `.wasm`
 * CompiledWasm bundling rule) so `evalPipe`, `exportMesh`, `renderPng`,
 * `drawSvg`, `getSpec`, and `loadForma()` work with zero setup.
 */

import formaWasm from "../wasm/forma.wasm";
import { _setDefaultWasmModule } from "./edge.mjs";

_setDefaultWasmModule(formaWasm);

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
