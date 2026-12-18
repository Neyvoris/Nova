// Injected into the page before any of its scripts run (check-site.mjs).
// three.js announces every Scene and WebGLRenderer it creates to
// window.__THREE_DEVTOOLS__; we listen there, remember the camera the page
// renders with, and can later describe the scene in text and render it from
// other angles. Also lets check-site pause the page's animation loop.
(() => {
  const S = { scenes: [], renderers: [], scene: null, camera: null, renderer: null };
  const wrap = (renderer) => {
    if (renderer.__csWrapped || typeof renderer.render !== "function") return;
    const original = renderer.render;
    renderer.render = function (scene, camera) {
      S.scene = scene; S.camera = camera; S.renderer = this;
      return original.call(this, scene, camera);
    };
    renderer.__csWrapped = true;
  };
  const hub = new EventTarget();
  hub.addEventListener("observe", (e) => {
    const o = e.detail;
    if (!o) return;
    if (o.isScene) S.scenes.push(o);
    else if (o.domElement && typeof o.render === "function") {
      S.renderers.push(o);
      // `render` may be assigned after the announcement; wrap once the constructor is done.
      setTimeout(() => wrap(o), 0);
    }
  });
  window.__THREE_DEVTOOLS__ = hub;

  const raf = window.requestAnimationFrame.bind(window);
  let held = [];
  let paused = false;
  window.requestAnimationFrame = (cb) => (paused ? (held.push(cb), 0) : raf(cb));

  const r3 = (v) => Math.round(v * 1000) / 1000;
  const fmt = (v) => `${r3(v[0])},${r3(v[1])},${r3(v[2])}`;

  function worldBox(o) {
    const g = o.geometry;
    if (!g) return null;
    if (!g.boundingBox) g.computeBoundingBox();
    const b = g.boundingBox;
    if (!b || !isFinite(b.min.x)) return null;
    const e = o.matrixWorld.elements;
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    for (const x of [b.min.x, b.max.x]) for (const y of [b.min.y, b.max.y]) for (const z of [b.min.z, b.max.z]) {
      const p = [e[0] * x + e[4] * y + e[8] * z + e[12], e[1] * x + e[5] * y + e[9] * z + e[13], e[2] * x + e[6] * y + e[10] * z + e[14]];
      for (let i = 0; i < 3; i++) { min[i] = Math.min(min[i], p[i]); max[i] = Math.max(max[i], p[i]); }
    }
    return { min, max, size: max.map((v, i) => v - min[i]), center: max.map((v, i) => (v + min[i]) / 2) };
  }
  const shownInTree = (o) => { for (let x = o; x; x = x.parent) if (x.visible === false) return false; return true; };
  const colorName = (hex) => {
    const r = (hex >> 16) & 255, g = (hex >> 8) & 255, b = hex & 255;
    const mx = Math.max(r, g, b) / 255, mn = Math.min(r, g, b) / 255, l = (mx + mn) / 2, d = mx - mn;
    const s = d === 0 ? 0 : d / (1 - Math.abs(2 * l - 1));
    if (s < 0.2) return l < 0.15 ? "black" : l < 0.4 ? "dark grey" : l < 0.75 ? "grey" : "white";
    let h = mx === r / 255 ? ((g - b) / 255 / d) % 6 : mx === g / 255 ? (b - r) / 255 / d + 2 : (r - g) / 255 / d + 4;
    h = (h * 60 + 360) % 360;
    const n = h < 15 || h >= 345 ? "red" : h < 40 ? "orange" : h < 70 ? "yellow" : h < 160 ? "green" : h < 200 ? "cyan" : h < 260 ? "blue" : h < 300 ? "purple" : "pink";
    return (l < 0.3 ? "dark " : l > 0.75 ? "light " : "") + n;
  };
  const nameOf = (o) => {
    const own = o.name || "";
    const parent = o.parent && !o.parent.isScene && o.parent.name ? o.parent.name + "/" : "";
    return (parent + (own || o.geometry?.type?.replace("Geometry", "") || o.type)).slice(0, 40);
  };

  function analyze() {
    const scene = S.scene || S.scenes[S.scenes.length - 1];
    if (!scene) return null;
    scene.updateMatrixWorld(true);
    const parts = [];
    let lights = 0;
    scene.traverse((o) => {
      if (o.isLight) lights++;
      if (!(o.isMesh || o.isLine || o.isPoints) || !shownInTree(o)) return;
      const box = worldBox(o);
      if (!box) return;
      const m = Array.isArray(o.material) ? o.material[0] : o.material;
      const e = o.matrixWorld.elements;
      const yAxis = [e[4], e[5], e[6]];
      const len = Math.hypot(...yAxis) || 1;
      parts.push({
        o, name: nameOf(o), type: o.geometry.type, box,
        color: m && m.color ? colorName(m.color.getHex()) : "?", opacity: m ? (m.transparent ? m.opacity : 1) : 1,
        axisUp: Math.abs(yAxis[1] / len), params: o.geometry.parameters || {},
      });
    });
    const sizes = parts.map((p) => Math.max(...p.box.size)).sort((a, b) => a - b);
    const median = sizes[Math.floor(sizes.length / 2)] || 1;
    // Ground: a big flat part; sky/backdrop: something far bigger than everything else.
    const isGround = (p) => (p.type.startsWith("Plane") || p.box.size[1] < 0.02 * Math.max(p.box.size[0], p.box.size[2])) && Math.max(p.box.size[0], p.box.size[2]) > 8 * median;
    const ground = parts.filter(isGround).sort((a, b) => b.box.max[1] - a.box.max[1])[0];
    const model = parts.filter((p) => p !== ground && !isGround(p) && Math.max(...p.box.size) < 30 * median);
    const lines = [], issues = [];
    if (!model.length) return { lines: ["3D: scene found, but no visible objects in it"], issues, canRender: false };
    const min = [0, 1, 2].map((i) => Math.min(...model.map((p) => p.box.min[i])));
    const max = [0, 1, 2].map((i) => Math.max(...model.map((p) => p.box.max[i])));
    const size = max.map((v, i) => v - min[i]);
    const big = Math.max(...size);
    S.center = max.map((v, i) => (v + min[i]) / 2);
    S.big = big;
    const groundY = ground ? ground.box.max[1] : null;
    lines.push(`3D SCENE: ${parts.length} visible parts, ${lights} lights${ground ? `, ground at y=${r3(groundY)}` : ", no ground plane"}`);
    lines.push(`model (all parts except ground/backdrop): size x=${r3(size[0])} (left-right) y=${r3(size[1])} (height) z=${r3(size[2])} (front-back), from (${fmt(min)}) to (${fmt(max)})`);
    if (S.camera) {
      const c = S.camera.position;
      lines.push(`camera at (${fmt([c.x, c.y, c.z])})${S.camera.fov ? `, fov ${S.camera.fov}` : ""}`);
    }
    // Checks.
    const tol = 0.02 * big;
    if (groundY !== null) {
      if (min[1] > groundY + tol) issues.push(`the whole model floats ${r3(min[1] - groundY)} above the ground`);
      for (const p of model) if (p.box.min[1] < groundY - tol) issues.push(`${p.name} goes ${r3(groundY - p.box.min[1])} below the ground`);
    }
    const wheelLike = model.filter((p) => /wheel|tire|tyre|rim|колес|шин|диск/i.test(p.name) || ((p.type.startsWith("Cylinder") || p.type.startsWith("Torus")) && Math.max(...p.box.size) < 0.45 * big && Math.max(...p.box.size) > 0.08 * big));
    const wheels = wheelLike.filter((p) => !/rim|диск|hub|cap/i.test(p.name));
    if (wheels.length) {
      const floor = groundY ?? min[1];
      lines.push(`wheels (guessed from names/cylinders): ${wheels.length}`);
      for (const w of wheels) {
        const flat = w.type.startsWith("Cylinder") && w.axisUp > 0.7;
        const gap = w.box.min[1] - floor;
        lines.push(`  ${w.name}: center (${fmt(w.box.center)}), diameter ~${r3(Math.max(...w.box.size))}, bottom ${gap > tol ? `${r3(gap)} ABOVE` : gap < -tol ? `${r3(-gap)} BELOW` : "on"} the ${groundY !== null ? "ground" : "lowest point"}${flat ? ", LYING FLAT" : ""}`);
        if (flat) issues.push(`${w.name} is lying flat like a coin on a table (cylinder axis is vertical): rotate it 90° (e.g. rotation.z = Math.PI / 2 if the car points along z)`);
        if (gap > tol) issues.push(`${w.name} does not touch the ground (bottom is ${r3(gap)} higher)`);
      }
      const ys = wheels.map((w) => w.box.center[1]);
      if (Math.max(...ys) - Math.min(...ys) > tol * 2) issues.push("wheels are at different heights");
    }
    // Parts that touch nothing else.
    for (const p of model) {
      if (model.length < 2) break;
      const near = model.some((q) => q !== p && [0, 1, 2].every((i) => p.box.min[i] <= q.box.max[i] + tol && q.box.min[i] <= p.box.max[i] + tol));
      if (!near) issues.push(`${p.name} floats on its own: it touches no other part`);
    }
    for (const p of model) if (p.opacity < 0.05) issues.push(`${p.name} is fully transparent (opacity ${p.opacity})`);
    // Where the model sits on screen.
    if (S.camera && S.camera.projectionMatrix) {
      S.camera.updateMatrixWorld(true);
      const shot = project(min, max, S.camera);
      if (shot) {
        lines.push(`on screen the model covers x ${shot.x0}%..${shot.x1}%, y ${shot.y0}%..${shot.y1}% of the canvas`);
        if (shot.behind) issues.push("part of the model is behind the camera");
        else if (shot.x0 < 0 || shot.x1 > 100 || shot.y0 < 0 || shot.y1 > 100) issues.push("the model is cut off at the edge of the view");
        else if ((shot.x1 - shot.x0) < 15 && (shot.y1 - shot.y0) < 15) issues.push("the model looks tiny on screen (camera too far)");
      }
    }
    lines.push("PARTS (name: shape, color, size x*y*z, center):");
    const listed = model.slice(0, 60);
    for (const p of listed) {
      lines.push(`  ${p.name}: ${p.type.replace("Geometry", "")}, ${p.color}${p.opacity < 1 ? ` (opacity ${r3(p.opacity)})` : ""}, ${r3(p.box.size[0])}*${r3(p.box.size[1])}*${r3(p.box.size[2])}, at (${fmt(p.box.center)})`);
    }
    if (model.length > listed.length) lines.push(`  ... and ${model.length - listed.length} more parts`);
    return { lines, issues: [...new Set(issues)].slice(0, 30), canRender: !!(S.renderer && S.camera) };
  }

  function project(min, max, cam) {
    const v = cam.matrixWorldInverse.elements, p = cam.projectionMatrix.elements;
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, behind = false;
    for (const x of [min[0], max[0]]) for (const y of [min[1], max[1]]) for (const z of [min[2], max[2]]) {
      const c = [v[0] * x + v[4] * y + v[8] * z + v[12], v[1] * x + v[5] * y + v[9] * z + v[13], v[2] * x + v[6] * y + v[10] * z + v[14]];
      const cx = p[0] * c[0] + p[4] * c[1] + p[8] * c[2] + p[12];
      const cy = p[1] * c[0] + p[5] * c[1] + p[9] * c[2] + p[13];
      const cw = p[3] * c[0] + p[7] * c[1] + p[11] * c[2] + p[15];
      if (cw <= 0) { behind = true; continue; }
      const sx = (cx / cw + 1) * 50, sy = (1 - cy / cw) * 50;
      x0 = Math.min(x0, sx); x1 = Math.max(x1, sx); y0 = Math.min(y0, sy); y1 = Math.max(y1, sy);
    }
    if (!isFinite(x0)) return null;
    return { x0: Math.round(x0), x1: Math.round(x1), y0: Math.round(y0), y1: Math.round(y1), behind };
  }

  const saved = {};
  window.__cs3d = {
    analyze,
    pause() { paused = true; },
    resume() { paused = false; const q = held; held = []; q.forEach((cb) => raf(cb)); },
    canvasRect() {
      const el = S.renderer && S.renderer.domElement;
      if (!el) return null;
      const r = el.getBoundingClientRect();
      return { x: Math.max(0, r.left), y: Math.max(0, r.top), width: Math.min(r.width, innerWidth), height: Math.min(r.height, innerHeight) };
    },
    // Render the scene from a direction (unit vector) around the model, or with the page's own camera.
    view(dir) {
      const cam = S.camera, ren = S.renderer, scene = S.scene;
      if (!cam || !ren || !scene) return false;
      if (!saved.pos) { saved.pos = cam.position.clone(); saved.quat = cam.quaternion.clone(); saved.up = cam.up.clone(); }
      if (dir) {
        const fov = (cam.fov || 50) * Math.PI / 180;
        const dist = (S.big || 1) / (2 * Math.tan(fov / 2)) * 1.4 + (S.big || 1) * 0.5;
        const c = S.center || [0, 0, 0];
        cam.up.set(...(Math.abs(dir[1]) > 0.9 ? [0, 0, -1] : [0, 1, 0]));
        cam.position.set(c[0] + dir[0] * dist, c[1] + dir[1] * dist, c[2] + dir[2] * dist);
        cam.lookAt(c[0], c[1], c[2]);
      } else {
        cam.position.copy(saved.pos); cam.quaternion.copy(saved.quat); cam.up.copy(saved.up);
      }
      cam.updateMatrixWorld(true);
      ren.render(scene, cam);
      return true;
    },
    restore() { if (saved.pos) this.view(null); },
    // Turn a screenshot into a text picture: one letter per cell for its main color, "." = background.
    async picture(dataUrl, cols) {
      const img = new Image();
      img.src = dataUrl;
      await img.decode();
      const rows = Math.max(6, Math.round((cols * img.height) / img.width / 2.1));
      const cw = 6, ch = 12;
      const c = document.createElement("canvas");
      c.width = cols * cw; c.height = rows * ch;
      const g = c.getContext("2d");
      g.drawImage(img, 0, 0, c.width, c.height);
      const px = g.getImageData(0, 0, c.width, c.height).data;
      const cells = [];
      for (let r = 0; r < rows; r++) for (let k = 0; k < cols; k++) {
        let R = 0, G = 0, B = 0, n = 0;
        for (let y = r * ch + 2; y < r * ch + ch - 2; y += 2) for (let x = k * cw + 1; x < k * cw + cw - 1; x += 2) {
          const i = (y * c.width + x) * 4; R += px[i]; G += px[i + 1]; B += px[i + 2]; n++;
        }
        cells.push([R / n, G / n, B / n]);
      }
      // Background = the most common color along the picture's border.
      const border = cells.filter((_, i) => i < cols || i >= (rows - 1) * cols || i % cols === 0 || i % cols === cols - 1);
      const key = (p) => p.map((v) => Math.round(v / 24)).join(",");
      const counts = new Map();
      for (const p of border) counts.set(key(p), (counts.get(key(p)) || 0) + 1);
      const bgKey = [...counts.entries()].sort((a, b) => b[1] - a[1])[0][0];
      const bg = border.find((p) => key(p) === bgKey);
      const letter = ([r, g, b]) => {
        const mx = Math.max(r, g, b) / 255, mn = Math.min(r, g, b) / 255, l = (mx + mn) / 2, d = mx - mn;
        const s = d === 0 ? 0 : d / (1 - Math.abs(2 * l - 1));
        if (s < 0.22 || d < 0.08) return l < 0.12 ? "K" : l < 0.35 ? "D" : l < 0.7 ? "S" : "W";
        let h = mx === r / 255 ? ((g - b) / 255 / d) % 6 : mx === g / 255 ? (b - r) / 255 / d + 2 : (r - g) / 255 / d + 4;
        h = (h * 60 + 360) % 360;
        return h < 15 || h >= 345 ? "R" : h < 40 ? "O" : h < 70 ? "Y" : h < 160 ? "G" : h < 200 ? "C" : h < 260 ? "B" : h < 300 ? "V" : "M";
      };
      const out = [];
      let filled = 0;
      for (let r = 0; r < rows; r++) {
        let line = "";
        for (let k = 0; k < cols; k++) {
          const p = cells[r * cols + k];
          const dist = Math.hypot(p[0] - bg[0], p[1] - bg[1], p[2] - bg[2]);
          if (dist < 28) line += ".";
          else { line += letter(p); filled++; }
        }
        out.push(line);
      }
      // Drop empty rows at top and bottom.
      while (out.length > 2 && /^\.+$/.test(out[0])) out.shift();
      while (out.length > 2 && /^\.+$/.test(out[out.length - 1])) out.pop();
      return { text: out.join("\n"), filled: Math.round((filled / (rows * cols)) * 100), background: letter(bg) };
    },
  };
})();
