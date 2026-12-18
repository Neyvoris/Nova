/**
 * Node.js Blender CLI bridge for exporting `.blend` files from glTF 2.0 (`.glb`) bytes.
 * Used only by CLI/MCP entrypoints in `bin/`; never imported by edge/browser bundles in `lib/`.
 */

import { execFile } from "node:child_process";
import { mkdir, unlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);
let seq = 0;

/** Convert `.glb` bytes into a `.blend` file using a local Blender executable. */
export async function writeBlendFromGlbBytes(glbBytes, outPath) {
  const absOut = resolve(outPath);
  await mkdir(dirname(absOut), { recursive: true });

  const tmpGlb = join(tmpdir(), `forma_blend_bridge_${process.pid}_${++seq}.glb`);
  await writeFile(tmpGlb, glbBytes);

  const py =
    `import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); ` +
    `bpy.ops.import_scene.gltf(filepath=${JSON.stringify(tmpGlb)}); ` +
    `bpy.ops.wm.save_as_mainfile(filepath=${JSON.stringify(absOut)})`;

  const envBin = process.env.BLENDER_BIN?.trim();
  const candidates = envBin
    ? [envBin]
    : process.platform === "darwin"
      ? ["blender", "/Applications/Blender.app/Contents/MacOS/Blender"]
      : ["blender"];

  const timeoutMs = Math.min(
    600_000,
    Math.max(5_000, Number(process.env.BLENDER_TIMEOUT_SECS || 60) * 1000 || 60_000)
  );
  try {
    let lastErr = null;
    for (const bin of candidates) {
      try {
        await execFileAsync(bin, ["--background", "--factory-startup", "--python-expr", py], {
          timeout: timeoutMs,
        });
        return;
      } catch (err) {
        if (err && err.code === "ENOENT") {
          lastErr = err;
          continue;
        }
        if (err && err.killed) {
          throw new Error(`Blender .blend export timed out after ${Math.round(timeoutMs / 1000)}s (${bin})`);
        }
        const detail = (err?.stderr || err?.stdout || err?.message || String(err)).trim();
        throw new Error(`Blender .blend export failed (${bin}): ${detail}`);
      }
    }
    throw new Error(
      `Blender executable not found for .blend export (tried: ${candidates.join(", ")}; ` +
        `install Blender or set BLENDER_BIN=/path/to/blender)`
    );
  } finally {
    await unlink(tmpGlb).catch(() => {});
  }
}
