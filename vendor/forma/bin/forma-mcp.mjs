#!/usr/bin/env node
/**
 * forma-3d-mcp — Compact stdio JSON-RPC 2.0 MCP server (4 tools, ~1,000 o200k tokens).
 * Powered by Forma's bundled pure-Rust WebAssembly engine (zero external dependencies).
 * Full parity with native `forma-mcp`: fused `eval(out=[...])`, batched `export(paths=[...])`,
 * named `view`, single-part `inspect(part=...)`, staleness tracking, and `--log`/`FORMA_MCP_LOG`.
 */

import { readFileSync } from "node:fs";
import { appendFile, mkdir, readFile, stat, writeFile } from "node:fs/promises";
import { dirname, extname } from "node:path";
import { performance } from "node:perf_hooks";
import { createInterface } from "node:readline";
import { loadForma } from "../lib/index.mjs";
import { writeBlendFromGlbBytes } from "./blend-bridge.mjs";

const VERSION = JSON.parse(
  readFileSync(new URL("../package.json", import.meta.url), "utf-8")
).version;

function buildToolsSchema(specPipe) {
  return [
    {
      name: "eval",
      description: `Run Forma-Pipe (strict=true default auto-rolls back; auto-lints; out[] exports + inline PNG).\n${specPipe}`,
      inputSchema: {
        type: "object",
        properties: {
          code: { type: "string" },
          strict: { type: "boolean" },
          out: {
            type: "array",
            items: { type: "string" },
            description: "Export/render paths (.png returns inline).",
          },
          part: { type: "string" },
          scene: { type: "boolean", description: "All parts." },
          size: { type: "integer" },
          view: {
            type: "string",
            enum: ["quad", "front", "back", "right", "left", "top", "iso"],
          },
        },
        required: ["code"],
      },
    },
    {
      name: "inspect",
      description: "Scene invariants, single-part features, full lint/contacts, or topic spec.",
      inputSchema: {
        type: "object",
        properties: {
          topic: {
            type: "string",
            enum: ["deform", "curves", "uv", "remesh", "scene"],
            description: "Spec topic.",
          },
          part: { type: "string" },
          lint: { type: "boolean" },
        },
      },
    },
    {
      name: "tx",
      description: "CoW snapshot (eval strict=true already auto-rolls back errors).",
      inputSchema: {
        type: "object",
        properties: {
          action: { type: "string", enum: ["checkpoint", "rollback", "undo", "reset"] },
          tag: { type: "string" },
        },
        required: ["action"],
      },
    },
    {
      name: "export",
      description: "Export .glb/.step/.3mf/.stl/.obj/.svg/.blend/.png (PNGs return inline).",
      inputSchema: {
        type: "object",
        properties: {
          path: { type: "string" },
          paths: { type: "array", items: { type: "string" } },
          part: { type: "string" },
          scene: { type: "boolean", description: "All parts." },
          size: { type: "integer", description: "PNG px." },
          view: { type: "string", description: "quad|front|back|right|left|top|iso" },
        },
      },
    },
  ];
}

function parseLogPath(argv, envLog) {
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--log" && i + 1 < argv.length) {
      const val = argv[i + 1].trim();
      if (val) return val;
    } else if (argv[i].startsWith("--log=")) {
      const val = argv[i].slice("--log=".length).trim();
      if (val) return val;
    }
  }
  const envVal = typeof envLog === "string" ? envLog.trim() : "";
  return envVal || null;
}

function collectEvalOutPaths(args) {
  if (args?.out == null) return [];
  if (typeof args.out === "string") {
    const s = args.out.trim();
    if (!s) throw new Error("'out' path must be non-empty");
    return [s];
  }
  if (!Array.isArray(args.out)) {
    throw new Error("'out' must be a path string or array of path strings");
  }
  const out = [];
  for (const item of args.out) {
    if (typeof item !== "string" || !item.trim()) {
      throw new Error("every entry in 'out' must be a non-empty string");
    }
    const s = item.trim();
    if (!out.includes(s)) out.push(s);
  }
  return out;
}

function collectExportPaths(args) {
  const out = [];
  if (args?.path !== undefined) {
    if (typeof args.path !== "string" || !args.path.trim()) {
      throw new Error("'path' must be a non-empty string");
    }
    out.push(args.path.trim());
  }
  if (args?.paths !== undefined) {
    if (!Array.isArray(args.paths)) {
      throw new Error("'paths' must be an array of non-empty strings");
    }
    for (const item of args.paths) {
      if (typeof item !== "string" || !item.trim()) {
        throw new Error("every entry in 'paths' must be a non-empty string");
      }
      const s = item.trim();
      if (!out.includes(s)) out.push(s);
    }
  }
  if (out.length === 0) {
    throw new Error("missing 'path' or non-empty 'paths'");
  }
  return out;
}

async function exportSinglePath(session, p, { part, isScene, size, view }) {
  const parent = dirname(p);
  if (parent && parent !== ".") {
    await mkdir(parent, { recursive: true });
  }
  const ext = extname(p).replace(/^\./, "").toLowerCase();
  if (isScene) {
    const partsCount = Object.keys(session.inspect().parts ?? {}).length;
    if (ext === "png") {
      const t0 = performance.now();
      const bytes = session.exportViewPngBytes({ size, view, scene: true });
      await writeFile(p, bytes);
      const ms = performance.now() - t0;
      return [
        `OK rendered ${size}x${size} scene ${view} preview '${p}' (parts=${partsCount}) [${ms.toFixed(2)}ms]`,
        bytes,
      ];
    }
    if (ext === "svg") {
      const t0 = performance.now();
      const svg = session.exportSceneSvg();
      await writeFile(p, svg, "utf-8");
      const ms = performance.now() - t0;
      return [
        `OK drew scene engineering blueprint '${p}' (parts=${partsCount}) [${ms.toFixed(2)}ms]`,
        null,
      ];
    }
    if (ext === "blend") {
      await writeBlendFromGlbBytes(session.exportSceneBytes("glb"), p);
      const byteLen = (await stat(p)).size;
      return [`OK exported multi-node scene '${p}' (${byteLen} bytes, parts=${partsCount})`, null];
    }
    const bytes = session.exportSceneBytes(ext);
    await writeFile(p, bytes);
    return [`OK exported multi-node scene '${p}' (${bytes.length} bytes, parts=${partsCount})`, null];
  }

  const t0 = performance.now();
  if (ext === "png") {
    const bytes = session.exportViewPngBytes({ part, size, view, scene: false });
    await writeFile(p, bytes);
    const ms = performance.now() - t0;
    return [`OK rendered ${size}x${size} ${view} preview '${p}' [${ms.toFixed(2)}ms]`, bytes];
  }
  if (ext === "blend") {
    await writeBlendFromGlbBytes(session.exportBytes("glb", { part }), p);
  } else {
    const writtenBytes = session.exportBytes(ext, { part, size });
    await writeFile(p, writtenBytes);
  }
  const ms = performance.now() - t0;
  if (ext === "svg") {
    return [`OK drew engineering blueprint '${p}' [${ms.toFixed(2)}ms]`, null];
  }
  const inv = session.invariants(part);
  return [
    `OK exported '${p}' V=${inv.verts} F=${inv.faces} WT=${inv.watertight ? "ok" : "BAD"} NM=${inv.non_manifold_edges} vol=${Number(inv.volume).toFixed(3)}`,
    null,
  ];
}

function multiPartSingleExportNote(session, part, isScene) {
  if (isScene || part) return null;
  const sync = session.syncStatus();
  const count = Number(sync.parts ?? 0);
  if (count <= 1) return null;
  const last = sync.last_part || "last";
  return `NOTE: exported last part '${last}' only (parts=${count}); pass scene=true for all parts`;
}

async function preloadLocalAssets(session, code) {
  const re = /\b(?:load|import)\s*\(\s*(?:(?:path|file)\s*=\s*)?["']([^"']+)["']/g;
  const seen = new Set();
  for (const m of code.matchAll(re)) {
    const key = m[1].trim();
    if (!key || seen.has(key)) continue;
    seen.add(key);
    try {
      const bytes = await readFile(key);
      session.insertAsset(key, bytes);
    } catch {
      // Let Forma's own load() report missing/invalid files cleanly
    }
  }
}

async function handleToolCall(engine, session, name, args) {
  try {
    if (name === "eval") {
      if (typeof args?.code !== "string") {
        return [true, "ERR: missing 'code' string", []];
      }
      const outPaths = collectEvalOutPaths(args);
      const strict = args.strict == null ? true : Boolean(args.strict);
      await preloadLocalAssets(session, args.code);
      const obs = session.eval(args.code, { strict });
      const lines = [obs.text];
      const critique = session.lint().critique;
      if (typeof critique === "string" && critique.length > 0) {
        lines.push(critique);
      }
      if (outPaths.length === 0) {
        return [false, lines.join("\n"), []];
      }
      const part = typeof args.part === "string" ? args.part.trim() : "";
      const isScene = args.scene === true;
      const size = Number.isInteger(args.size) ? args.size : 512;
      const view =
        typeof args.view === "string" && args.view.trim().length > 0 ? args.view.trim() : "quad";
      const pngs = [];
      for (const p of outPaths) {
        try {
          const [msg, pngBytes] = await exportSinglePath(session, p, { part, isScene, size, view });
          lines.push(msg);
          if (pngBytes) pngs.push(pngBytes);
        } catch (exportErr) {
          const detail = exportErr instanceof Error ? exportErr.message : String(exportErr);
          const rev = session.syncStatus().rev;
          lines.push(`ERR: export '${p}' failed after eval succeeded (scene at r${rev}): ${detail}`);
          return [true, lines.join("\n"), []];
        }
      }
      const note = multiPartSingleExportNote(session, part, isScene);
      if (note) lines.push(note);
      return [false, lines.join("\n"), pngs];
    }
    if (name === "inspect") {
      if (typeof args?.topic === "string" && args.topic.trim().length > 0) {
        return [false, engine.specTopic(args.topic), []];
      }
      if (args?.lint === true) {
        return [false, session.lint().text, []];
      }
      if (typeof args?.part === "string" && args.part.trim().length > 0) {
        const partName = args.part.trim();
        const obsText = session.inspectPart(partName);
        const featText = session.features(partName).text;
        return [false, `${obsText}\n${featText}`, []];
      }
      const obs = session.inspect();
      return [false, obs.text, []];
    }
    if (name === "tx") {
      const action = typeof args?.action === "string" ? args.action : "";
      const tag = typeof args?.tag === "string" ? args.tag : "default";
      const msg = session.tx(action, tag);
      return [false, msg, []];
    }
    if (name === "export") {
      const paths = collectExportPaths(args);
      const part = typeof args.part === "string" ? args.part.trim() : "";
      const isScene = args.scene === true;
      const size = Number.isInteger(args.size) ? args.size : 512;
      const view =
        typeof args.view === "string" && args.view.trim().length > 0 ? args.view.trim() : "quad";
      const lines = [];
      const pngs = [];
      for (const p of paths) {
        const [msg, pngBytes] = await exportSinglePath(session, p, { part, isScene, size, view });
        lines.push(msg);
        if (pngBytes) pngs.push(pngBytes);
      }
      const note = multiPartSingleExportNote(session, part, isScene);
      if (note) lines.push(note);
      return [false, lines.join("\n"), pngs];
    }
    return [true, `ERR: unknown tool '${name}' (valid: eval, inspect, tx, export)`, []];
  } catch (err) {
    return [true, `ERR: ${err instanceof Error ? err.message : String(err)}`, []];
  }
}

async function appendJournal(logPath, recSeq, tool, args, session, isError, text, pngs, ms) {
  try {
    const parent = dirname(logPath);
    if (parent && parent !== ".") {
      await mkdir(parent, { recursive: true });
    }
    let sync = { rev: 0, stale_render: false, stale_export: false };
    try {
      sync = session.syncStatus();
    } catch {
      // Ignore if session trapped
    }
    const entry = {
      rec: `r${recSeq}`,
      tool,
      rev: sync.rev,
      ms: Math.round(ms * 100) / 100,
      ok: !isError,
      stale_render: sync.stale_render,
      stale_export: sync.stale_export,
      images: isError ? 0 : pngs.length,
      args,
      summary: String(text || "").split("\n")[0] || "",
      text,
    };
    await appendFile(logPath, JSON.stringify(entry) + "\n", "utf-8");
  } catch {
    // Non-fatal journal write failure
  }
}

async function runServer() {
  const logPath = parseLogPath(process.argv.slice(2), process.env.FORMA_MCP_LOG);
  let engine = await loadForma();
  const specPipe = engine.spec({ dialect: "pipe", gbnf: false });
  const tools = buildToolsSchema(specPipe);
  let session = engine.createSession();
  let recSeq = 0;

  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  const send = (obj) => process.stdout.write(JSON.stringify(obj) + "\n");

  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;

    let req;
    try {
      req = JSON.parse(trimmed);
    } catch (err) {
      send({
        jsonrpc: "2.0",
        id: null,
        error: { code: -32700, message: `parse error: ${err.message}` },
      });
      continue;
    }

    if (!req || typeof req !== "object" || Array.isArray(req)) continue;
    if (req.id === undefined) continue;
    const { id, method } = req;

    if (method === "initialize") {
      send({
        jsonrpc: "2.0",
        id,
        result: {
          protocolVersion: "2024-11-05",
          capabilities: { tools: {} },
          serverInfo: { name: "forma-mcp", version: VERSION },
        },
      });
    } else if (method === "ping") {
      send({ jsonrpc: "2.0", id, result: {} });
    } else if (method === "tools/list") {
      send({ jsonrpc: "2.0", id, result: { tools } });
    } else if (method === "tools/call") {
      const name = req.params?.name ?? "";
      const args = req.params?.arguments ?? {};
      recSeq += 1;
      const t0 = performance.now();
      const [isError, text, pngs] = await handleToolCall(engine, session, name, args);
      if (engine._trapped) {
        engine = await loadForma(undefined, { fresh: true });
        session = engine.createSession();
      }
      if (logPath) {
        await appendJournal(
          logPath,
          recSeq,
          name,
          args,
          session,
          isError,
          text,
          pngs,
          performance.now() - t0
        );
      }
      const content = [{ type: "text", text }];
      if (!isError && Array.isArray(pngs)) {
        for (const pngBytes of pngs) {
          if (pngBytes instanceof Uint8Array && pngBytes.length > 0) {
            content.push({
              type: "image",
              data: Buffer.from(pngBytes).toString("base64"),
              mimeType: "image/png",
            });
          }
        }
      }
      send({
        jsonrpc: "2.0",
        id,
        result: {
          content,
          isError,
        },
      });
    } else {
      send({
        jsonrpc: "2.0",
        id,
        error: { code: -32601, message: `method not found: ${method}` },
      });
    }
  }
  session.free();
}

runServer().catch((err) => {
  process.stderr.write(`ERR: ${err instanceof Error ? err.message : String(err)}\n`);
  process.exit(1);
});
