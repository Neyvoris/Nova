// Page checker for text-only AI models: opens a web page in invisible (headless)
// Microsoft Edge and prints, as text, what a person would notice on screen:
// JavaScript errors, missing files, broken images, the page layout (main parts with
// position and size), things wider than the screen, and the same check on a phone-size
// screen. Also saves a screenshot PNG for the human.
//
// Usage: node check-site.mjs <file path or URL> [--wait ms] [--shot out.png]
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, existsSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve, dirname, basename } from "node:path";
import { pathToFileURL } from "node:url";

const args = process.argv.slice(2);
if (!args.length || args[0] === "--help") {
  console.log("usage: check-site <file path or URL> [--wait ms] [--shot out.png]");
  process.exit(2);
}
const opt = (name, dflt) => {
  const i = args.indexOf(name);
  return i >= 0 && args[i + 1] ? args[i + 1] : dflt;
};
let target = args[0];
let shot = opt("--shot", null);
const settle = Number(opt("--wait", "1500"));
if (!/^[a-z]+:\/\//i.test(target)) {
  const path = resolve(target);
  if (!existsSync(path)) {
    console.log(`ERROR: file not found: ${path}`);
    process.exit(1);
  }
  target = pathToFileURL(path).href;
  shot ??= join(dirname(path), basename(path).replace(/\.[^.]+$/, "") + "-screenshot.png");
}

const EDGE = [
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
].find(existsSync);
if (!EDGE) {
  console.log("ERROR: Microsoft Edge not found");
  process.exit(1);
}

const profile = mkdtempSync(join(tmpdir(), "check-site-"));
const edge = spawn(EDGE, [
  "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", "--disable-extensions",
  "--allow-file-access-from-files", "about:blank",
], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let done = false;
async function finish(code) {
  if (done) return;
  done = true;
  try { edge.kill(); } catch {}
  await sleep(300);
  try { rmSync(profile, { recursive: true, force: true }); } catch {}
  process.exit(code);
}
setTimeout(() => { console.log("ERROR: timed out after 60 s"); finish(1); }, 60000);

// Edge writes its debugging port to DevToolsActivePort in the profile folder.
let port;
for (let i = 0; i < 100 && !port; i++) {
  await sleep(100);
  try { port = readFileSync(join(profile, "DevToolsActivePort"), "utf8").split("\n")[0].trim(); } catch {}
}
if (!port) { console.log("ERROR: Edge did not start"); await finish(1); }
const tabs = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
const page = tabs.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });

let nextId = 0;
const waiting = new Map();
const events = [];
ws.onmessage = (m) => {
  const msg = JSON.parse(m.data);
  if (msg.id && waiting.has(msg.id)) { waiting.get(msg.id)(msg); waiting.delete(msg.id); }
  else if (msg.method) events.push(msg);
};
const send = (method, params = {}) => new Promise((r) => {
  const id = ++nextId;
  waiting.set(id, r);
  ws.send(JSON.stringify({ id, method, params }));
});
const evaluate = async (expr) =>
  (await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true })).result?.result?.value;

await send("Page.enable");
await send("Runtime.enable");
await send("Log.enable");
await send("Network.enable");
// three.js hook (see check-3d.js): runs before the page's own scripts.
const HOOK = readFileSync(new URL("./check-3d.js", import.meta.url), "utf8");
await send("Page.addScriptToEvaluateOnNewDocument", { source: HOOK });

// Everything that happened, as readable lines.
const problems = () => {
  const out = [];
  const requests = new Map();
  for (const e of events) {
    const p = e.params;
    if (e.method === "Network.requestWillBeSent") requests.set(p.requestId, p.request.url);
    if (e.method === "Runtime.exceptionThrown") {
      const d = p.exceptionDetails;
      const text = d.exception?.description?.split("\n")[0] ?? d.text;
      out.push(`JS ERROR: ${text}  (line ${d.lineNumber + 1}, col ${d.columnNumber + 1})`);
    } else if (e.method === "Runtime.consoleAPICalled" && ["error", "warning", "assert"].includes(p.type)) {
      const text = p.args.map((a) => a.value ?? a.description ?? "").join(" ");
      const f = p.stackTrace?.callFrames?.[0];
      out.push(`CONSOLE ${p.type.toUpperCase()}: ${text}${f ? `  (line ${f.lineNumber + 1})` : ""}`);
    } else if (e.method === "Log.entryAdded" && ["error", "warning"].includes(p.entry.level)) {
      out.push(`BROWSER ${p.entry.level.toUpperCase()}: ${p.entry.text}${p.entry.url ? `  (${p.entry.url})` : ""}`);
    } else if (e.method === "Network.loadingFailed" && !p.canceled) {
      out.push(`MISSING FILE: ${requests.get(p.requestId) ?? "?"}  (${p.errorText})`);
    } else if (e.method === "Network.responseReceived" && p.response.status >= 400) {
      out.push(`MISSING FILE: ${p.response.url}  (HTTP ${p.response.status})`);
    }
  }
  return [...new Set(out)];
};

// Runs inside the page: layout summary and visual problems.
const INSPECT = `(() => {
  const W = innerWidth, H = innerHeight;
  const box = (el) => { const r = el.getBoundingClientRect(); return { x: Math.round(r.left), y: Math.round(r.top + scrollY), w: Math.round(r.width), h: Math.round(r.height) }; };
  const shown = (el) => { const s = getComputedStyle(el); const r = el.getBoundingClientRect(); if (s.display === 'none' || s.visibility === 'hidden' || r.width === 0 || r.height === 0) return false; let o = 1; for (let e = el; e && e.nodeType === 1; e = e.parentElement) o *= +getComputedStyle(e).opacity; return o > 0.05; };
  const label = (el) => { let t = el.tagName.toLowerCase(); if (el.id) t += '#' + el.id; else if (typeof el.className === 'string' && el.className.trim()) t += '.' + el.className.trim().split(/\\s+/)[0]; return t; };
  const text = (el) => (el.innerText || el.alt || el.getAttribute('aria-label') || el.value || '').replace(/\\s+/g, ' ').trim().slice(0, 60);
  const parts = [];
  for (const el of document.querySelectorAll('header,nav,main,section,article,aside,footer,h1,h2,h3,canvas,video,iframe,form,img,button,a.btn,.btn,[class*=hero],[class*=card]')) {
    if (parts.length >= 45) break;
    const b = box(el);
    parts.push({ el: label(el), ...b, shown: shown(el), text: ['header','nav','main','section','article','aside','footer','form'].includes(el.tagName.toLowerCase()) ? '' : text(el) });
  }
  const issues = [];
  const doc = document.documentElement;
  const rgb = (c) => (c.match(/[0-9.]+/g) || [0, 0, 0]).map(Number);
  const lum = ([r, g, b]) => [r, g, b].map(v => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }).reduce((a, v, i) => a + v * [0.2126, 0.7152, 0.0722][i], 0);
  const ratio = (a, b) => { const x = lum(a), y = lum(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); };
  // First solid background behind an element (canvas/images behind text are not seen; assume page background).
  const backdrop = (el) => { for (let e = el; e; e = e.parentElement) { const c = getComputedStyle(e).backgroundColor; const a = rgb(c); if (a.length < 4 || a[3] > 0.5) { if (c !== 'rgba(0, 0, 0, 0)') return c; } } return 'rgb(255, 255, 255)'; };
  if (!document.querySelector('meta[name=viewport]')) issues.push('no <meta name="viewport"> tag: phones will show a tiny zoomed-out desktop page');
  if (doc.scrollWidth > W + 2) issues.push('page is wider than the screen: ' + doc.scrollWidth + ' px vs ' + W + ' px (sideways scrolling)');
  for (const el of document.body ? document.body.querySelectorAll('*') : []) {
    const r = el.getBoundingClientRect();
    if (r.width > 0 && r.right > W + 8 && getComputedStyle(el).position !== 'fixed' && issues.length < 25) {
      const parent = el.parentElement && el.parentElement.getBoundingClientRect();
      if (!parent || parent.right <= W + 8) issues.push('sticks out to the right: ' + label(el) + ' (right edge ' + Math.round(r.right) + ' px)');
    }
  }
  for (const img of document.images) if (img.complete && img.naturalWidth === 0) issues.push('broken image: ' + (img.getAttribute('src') || '(no src)'));
  for (const el of document.querySelectorAll('h1,h2,h3,p,a,button,li,span')) {
    if (!shown(el) || !el.innerText.trim() || issues.length > 40) continue;
    const s = getComputedStyle(el);
    const contrast = ratio(rgb(s.color), rgb(backdrop(el)));
    if (contrast < 1.6 && !getComputedStyle(el).backgroundImage.includes('gradient')) issues.push('text hard to read, contrast ' + contrast.toFixed(2) + ':1 (color ' + s.color + ' on ' + backdrop(el) + '): ' + label(el) + ' "' + text(el) + '"');
    if (parseFloat(s.fontSize) < 10) issues.push('tiny text (' + s.fontSize + '): ' + label(el) + ' "' + text(el) + '"');
  }
  const bodyText = (document.body ? document.body.innerText : '').replace(/\\s+/g, ' ').trim();
  const fonts = [...document.fonts].filter(f => f.status === 'error').map(f => f.family);
  if (fonts.length) issues.push('fonts that failed to load: ' + [...new Set(fonts)].join(', '));
  if (!bodyText) issues.push('the page shows no text at all');
  const bg = getComputedStyle(document.body || doc).backgroundColor;
  return { title: document.title, W, H, pageHeight: doc.scrollHeight, bodyBg: bg, textStart: bodyText.slice(0, 300), parts, issues: [...new Set(issues)] };
})()`;

async function view(width, height, mobile) {
  await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile });
  events.length = 0;
  const loaded = new Promise((r) => {
    const t = setInterval(() => { if (events.some((e) => e.method === "Page.loadEventFired")) { clearInterval(t); r(); } }, 50);
    setTimeout(() => { clearInterval(t); r(); }, 20000);
  });
  const nav = await send("Page.navigate", { url: target });
  if (nav.result?.errorText) return { error: nav.result.errorText };
  await loaded;
  await sleep(settle); // let animations and scripts run
  // Scroll through the page so scroll-triggered content appears, then back to top.
  await evaluate(`(async () => { const wait = ms => new Promise(r => setTimeout(r, ms)); const frame = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))); for (let y = 0; y < document.documentElement.scrollHeight; y += innerHeight / 2) { scrollTo(0, y); await frame(); await wait(150); } scrollTo(0, document.documentElement.scrollHeight); await frame(); await wait(1000); scrollTo(0, 0); await frame(); await wait(400); })()`);
  return { info: await evaluate(INSPECT), problems: problems() };
}

const out = [];
out.push(`PAGE CHECK: ${target}`);
const desktop = await view(1366, 768, false);
if (desktop.error) {
  out.push(`ERROR: page could not be opened: ${desktop.error}`);
  console.log(out.join("\n"));
  await finish(1);
}
const d = desktop.info;
out.push(`title: "${d.title}" | desktop screen ${d.W}x${d.H} | page height ${d.pageHeight} px (${(d.pageHeight / d.H).toFixed(1)} screens) | page background ${d.bodyBg}`);
out.push(`text at the top: "${d.textStart}"`);
out.push("", `ERRORS AND MISSING FILES (${desktop.problems.length}):`);
out.push(...(desktop.problems.length ? desktop.problems.map((p) => "  - " + p) : ["  none"]));
out.push("", `LOOKS WRONG ON DESKTOP (${d.issues.length}):`);
out.push(...(d.issues.length ? d.issues.map((p) => "  - " + p) : ["  nothing found"]));
out.push("", "LAYOUT ON DESKTOP (element: x,y from page top-left, width x height):");
for (const p of d.parts) {
  out.push(`  ${p.el.padEnd(28)} ${`${p.x},${p.y}`.padStart(11)}  ${`${p.w}x${p.h}`.padEnd(10)}${p.shown ? "" : " HIDDEN"}${p.text ? `  "${p.text}"` : ""}`);
}
if (shot) {
  await send("Emulation.setDeviceMetricsOverride", { width: 1366, height: 768, deviceScaleFactor: 1, mobile: false });
  const png = await send("Page.captureScreenshot", { format: "png" });
  if (png.result?.data) { writeFileSync(shot, Buffer.from(png.result.data, "base64")); }
}
// 3D scenes (three.js): describe the parts and draw text pictures from several sides.
const scene = await evaluate("window.__cs3d && window.__cs3d.analyze()");
if (scene) {
  out.push("", ...scene.lines);
  out.push("", `LOOKS WRONG IN 3D (${scene.issues.length}):`);
  out.push(...(scene.issues.length ? scene.issues.map((p) => "  - " + p) : ["  nothing found by the automatic checks (still compare the pictures below with what it should look like)"]));
  if (scene.canRender) {
    await evaluate("window.__cs3d.pause()");
    await sleep(150);
    out.push("", "TEXT PICTURES OF THE 3D VIEW: one letter per spot = its main color. . background/sky, K black, D dark grey, S grey, W white, R red, O orange, Y yellow, G green, C cyan, B blue, V purple, M pink.");
    const views = [["as the page shows it", null, "page"], ["looking from +x toward the center", [1, 0.12, 0], "from-x"], ["looking from +z toward the center", [0, 0.12, 1], "from-z"], ["from above", [0, 1, 0.001], "top"]];
    const viewFiles = [];
    for (const [label, dir, tag] of views) {
      const ok = await evaluate(`window.__cs3d.view(${JSON.stringify(dir)})`);
      const rect = await evaluate("window.__cs3d.canvasRect()");
      if (!ok || !rect || rect.width < 10) continue;
      if (shot) {
        const full = await send("Page.captureScreenshot", { format: "png", clip: { ...rect, scale: 1 } });
        if (full.result?.data) {
          const file = shot.replace(/\.png$/i, "") + `-3d-${tag}.png`;
          writeFileSync(file, Buffer.from(full.result.data, "base64"));
          viewFiles.push(file);
        }
      }
      const png = await send("Page.captureScreenshot", { format: "png", clip: { ...rect, scale: 0.5 } });
      if (!png.result?.data) continue;
      const pic = await evaluate(`window.__cs3d.picture("data:image/png;base64,${png.result.data}", 64)`);
      if (pic) out.push("", `${label} (object covers ${pic.filled}% of the picture):`, pic.text);
    }
    await evaluate("window.__cs3d.restore(); window.__cs3d.resume()");
    if (viewFiles.length) out.push("", "3D VIEW PICTURES (open them with your read tool to look at the model):", ...viewFiles.map((f) => "  " + f));
  } else {
    out.push("  (could not find the renderer/camera, so no pictures)");
  }
}
const phone = await view(390, 844, false);
if (!phone.error) {
  const m = phone.info;
  out.push("", `PHONE SCREEN ${m.W}x${m.H}: page height ${m.pageHeight} px`);
  const extra = phone.problems.filter((p) => !desktop.problems.includes(p));
  const issues = [...extra, ...m.issues];
  out.push(...(issues.length ? issues.map((p) => "  - " + p) : ["  nothing found"]));
}
if (shot) out.push("", `SCREENSHOT: ${shot}  (open it with your read tool to see the page)`);
console.log(out.join("\n"));
ws.close();
await finish(0);
