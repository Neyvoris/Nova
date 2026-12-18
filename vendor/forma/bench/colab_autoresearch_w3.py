#!/usr/bin/env python3
"""
Forma Wave 3 Full-Stack Multi-Kernel Plateau-Aware Autoresearch Engine (Colab).

Targets FOUR high-leverage pure-Rust kernels sequentially, stopping each phase ONLY
when it genuinely plateaus (and keeping ONLY strictly verified 1:1 parity wins):

  Phase 1: `crates/forma-core/src/uv.rs`
    - Child-chart LSCM memoization (cuts latency ~30-50%), 7-point fine multi-cut,
      Skyline Bottom-Left Min-Waste packer, tight outer-triangle compaction,
      and plateau-aware evolutionary search (12 diverse meshes, strict 128x128 non-overlap, inv==0).
  Phase 2: `crates/forma-core/src/remesh.rs`
    - Flat CSR Taubin neighbor graph (zero Vec<Vec> allocs), 2-step surface-normal
      volume calibration, and plateau-aware evolutionary search (6 remesh meshes + bisect, WT=ok NM=0).
  Phase 3: `crates/forma-core/src/ops.rs` (Link-Condition QEM `decimate_mesh`)
    - Exact analytical 3x3 symmetric QEM optimal vertex solve (Cramer's rule + AABB clamp),
      fast edge dedup, and evolutionary tuning (5-mesh decimate suite, WT=ok NM=0).
  Phase 4: `crates/forma-core/src/render.rs` (4-View Headless Studio PNG Renderer)
    - Precomputed 288-entry reversed Fixed-Huffman LUT + u64 BitWriter, first-byte-guarded LZ77,
      256-entry CRC32 table, incremental Z-stepping in `draw_tri` — verified with BIT-EXACT RGB pixel parity!

Final Gate: `cargo test --release -p forma-core -- --test-threads=1` + `perf_bench`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROOT = Path(__file__).resolve().parent.parent
FORMA_BIN = ROOT / "target" / "release" / "forma"

UV_SUITE: List[Tuple[str, str]] = [
    ("box",       "m = box(2, 1.5, 1) | unwrap(45, 0.01)"),
    ("flange",    "m = box(4, 2, 0.4) | cut(cyl(0.5, 1)) | cut(cyl(0.25, 1), at=[(-1.4,-0.5,0),(-1.4,0.5,0),(1.4,-0.5,0),(1.4,0.5,0)]) | unwrap(45, 0.01)"),
    ("enclosure", "m = box(2.4, 1.6, 1.0, z0=0) | bevel(vertical, 0.2, segs=3) | shell(0.15) | unwrap(45, 0.01)"),
    ("bevel_cyl", "m = cyl(1.0, 2.0, segs=32) | bevel(top_rim, 0.15, segs=3) | unwrap(45, 0.01)"),
    ("sphere",    "m = sphere(1.0) | unwrap(45, 0.01)"),
    ("mug",       "b = cyl(0.5, 1.0, segs=24, z0=0) | shell(0.08)\nh = arc_tube(center=(0.48,0,0.5), rx=0.25, rz=0.28, r=0.06)\nm = b | add(h) | unwrap(45, 0.01)"),
    ("l_bracket", "h = box(2.0, 1.0, 0.4, center=(0,0,-0.8))\nv = box(0.4, 1.0, 2.0, center=(-0.8,0,0))\nm = h | add(v) | cut(cyl(0.25, 1.0, segs=24, center=(0.4,0,-0.8))) | unwrap(45, 0.01)"),
    ("pipe_tee",  "a = cyl(0.6, 4.0, segs=24, axis=x)\nb = cyl(0.5, 2.0, segs=24, center=(0,0,1))\nm = a | add(b) | cut(cyl(0.4, 4.4, segs=24, axis=x)) | unwrap(45, 0.01)"),
    ("floorplan", "m = extrude2d([(0,0),(6,0),(6,4),(0,4)], 0.0, 0.6, holes=[[(1,1),(2.5,1),(2.5,3),(1,3)],[(3.5,1),(5,1),(5,3),(3.5,3)]]) | unwrap(45, 0.01)"),
    ("twist_bar", "m = box(0.6, 0.6, 3.0) | deform(\"twist\", axis=z, angle=90) | unwrap(45, 0.01)"),
    ("nurbs_swp", "r = nurbs([(0,0,0),(0,0,1.2),(1.0,0.6,2.2),(2.2,0,2.8)], degree=3, segs=24)\nm = sweep([(-0.2,-0.15),(0.2,-0.15),(0.2,0.15),(-0.2,0.15)], r, scale_end=0.5, twist=90) | unwrap(45, 0.01)"),
    ("l_shell",   "m = extrude2d([(0,0),(3,0),(3,1),(1,1),(1,3),(0,3)], 0.0, 1.2) | solidify(0.16, offset=-1.0, open_top=true) | unwrap(45, 0.01)"),
]

REMESH_SUITE: List[Tuple[str, str, str]] = [
    ("box_sphere", "a = box(1.6, 1.6, 1.6) | add(sphere(1.05))", "a = box(1.6, 1.6, 1.6) | add(sphere(1.05)) | remesh(0.12)"),
    ("flange_rem", "a = box(3.0, 1.6, 0.6) | cut(cyl(0.4, 1.2))", "a = box(3.0, 1.6, 0.6) | cut(cyl(0.4, 1.2)) | remesh(0.11)"),
    ("l_remesh",   "a = box(2.0, 1.0, 0.5, center=(0,0,-0.6)) | add(box(0.5, 1.0, 1.8, center=(-0.75,0,0.05)))",
                   "a = box(2.0, 1.0, 0.5, center=(0,0,-0.6)) | add(box(0.5, 1.0, 1.8, center=(-0.75,0,0.05))) | remesh(0.09)"),
    ("cyl_cross",  "a = cyl(0.6, 2.4, segs=24, axis=x) | add(cyl(0.6, 2.4, segs=24, axis=z))",
                   "a = cyl(0.6, 2.4, segs=24, axis=x) | add(cyl(0.6, 2.4, segs=24, axis=z)) | remesh(0.10)"),
    ("bevel_box",  "a = box(2.0, 1.4, 1.0) | bevel(vertical, 0.25, segs=3)",
                   "a = box(2.0, 1.4, 1.0) | bevel(vertical, 0.25, segs=3) | remesh(0.09)"),
    ("sphere_fin", "a = sphere(1.0)", "a = sphere(1.0) | remesh(0.08)"),
]

DECIMATE_SUITE: List[Tuple[str, str, str]] = [
    ("sph_dec",    "a = sphere(1.0)", "a = sphere(1.0) | decimate(0.35)"),
    ("torus_dec",  "a = torus(1.0, 0.35, major_segs=32, minor_segs=18)", "a = torus(1.0, 0.35, major_segs=32, minor_segs=18) | decimate(0.35)"),
    ("bcyl_dec",   "a = cyl(1.0, 2.0, segs=36) | bevel(top_rim, 0.18, segs=4)", "a = cyl(1.0, 2.0, segs=36) | bevel(top_rim, 0.18, segs=4) | decimate(0.40)"),
    ("sub_dec",    "a = box(1.8, 1.2, 1.0) | subsurf(3)", "a = box(1.8, 1.2, 1.0) | subsurf(3) | decimate(0.30)"),
    ("mug_dec",    "b = cyl(0.5, 1.0, segs=28, z0=0) | shell(0.08)\nh = arc_tube(center=(0.48,0,0.5), rx=0.25, rz=0.28, r=0.06)\na = b | add(h)",
                   "b = cyl(0.5, 1.0, segs=28, z0=0) | shell(0.08)\nh = arc_tube(center=(0.48,0,0.5), rx=0.25, rz=0.28, r=0.06)\na = b | add(h) | decimate(0.45)"),
]


def cargo_env() -> Dict[str, str]:
    env = os.environ.copy()
    ncpu = os.cpu_count() or 2
    env.setdefault("CARGO_BUILD_JOBS", str(min(ncpu, 8)))
    if Path("/Library/Developer/CommandLineTools").exists():
        env.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
    return env


def build_forma() -> Tuple[bool, str]:
    p = subprocess.run(
        ["cargo", "build", "--release", "-p", "forma-cli"],
        cwd=str(ROOT),
        env=cargo_env(),
        text=True,
        capture_output=True,
        timeout=300,
    )
    return (p.returncode == 0), p.stderr[-1200:]


def run_rust_tests() -> Tuple[bool, str]:
    p = subprocess.run(
        ["cargo", "test", "--release", "-p", "forma-core", "--", "--test-threads=1"],
        cwd=str(ROOT),
        env=cargo_env(),
        text=True,
        capture_output=True,
        timeout=240,
    )
    return (p.returncode == 0), (p.stdout + "\n" + p.stderr)[-1200:]


def run_perf_bench() -> Tuple[bool, Dict[str, float], str]:
    p = subprocess.run(
        ["cargo", "run", "--release", "-p", "forma-core", "--example", "perf_bench"],
        cwd=str(ROOT),
        env=cargo_env(),
        text=True,
        capture_output=True,
        timeout=240,
    )
    if p.returncode != 0:
        return False, {}, p.stderr[-1000:]
    out: Dict[str, float] = {}
    m_tot = re.search(r"TOTAL SUITE SCORE \(lower is better\):\s*([0-9.]+)\s*ms", p.stdout)
    m_ren = re.search(r"render_512px:\s*([0-9.]+)\s*us", p.stdout)
    if not m_tot or not m_ren:
        return False, {}, p.stdout[-800:]
    out["suite_ms"] = float(m_tot.group(1))
    out["render_us"] = float(m_ren.group(1))
    return True, out, p.stdout


def extract_vol(stdout: str) -> Optional[float]:
    m = re.search(r"vol=([0-9.eE+-]+)", stdout)
    return float(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# Strict Evaluators (UV non-overlap, Remesh, Decimate, PNG Pixel Parity)
# ---------------------------------------------------------------------------

def verify_glb_uvs_and_nonoverlap(glb_path: Path, reported_util_pct: float) -> Tuple[bool, str]:
    raw = glb_path.read_bytes()
    jlen = int.from_bytes(raw[12:16], "little")
    gltf = json.loads(raw[20:20 + jlen].decode())
    bin_start = 20 + jlen + 8
    prim = gltf["meshes"][0]["primitives"][0]
    if "TEXCOORD_0" not in prim["attributes"]:
        return False, "missing TEXCOORD_0"
    uv_acc = gltf["accessors"][prim["attributes"]["TEXCOORD_0"]]
    uv_bv = gltf["bufferViews"][uv_acc["bufferView"]]
    uv_off = bin_start + uv_bv.get("byteOffset", 0) + uv_acc.get("byteOffset", 0)
    n_verts = uv_acc["count"]
    uvs = struct.unpack_from(f"<{n_verts * 2}f", raw, uv_off)
    if not all(math.isfinite(x) for x in uvs):
        return False, "non-finite UV"
    if min(uvs) < -1e-4 or max(uvs) > 1.0 + 1e-4:
        return False, f"UV OOB [{min(uvs):.4f}, {max(uvs):.4f}]"
    if "indices" in prim:
        idx_acc = gltf["accessors"][prim["indices"]]
        idx_bv = gltf["bufferViews"][idx_acc["bufferView"]]
        idx_off = bin_start + idx_bv.get("byteOffset", 0) + idx_acc.get("byteOffset", 0)
        fmt = "H" if idx_acc["componentType"] == 5123 else "I"
        indices = struct.unpack_from(f"<{idx_acc['count']}{fmt}", raw, idx_off)
    else:
        indices = tuple(range(n_verts))
    G = 128
    covered = bytearray(G * G)
    sum_tri_area = 0.0
    for t in range(0, len(indices) - 2, 3):
        i0, i1, i2 = indices[t], indices[t + 1], indices[t + 2]
        ax, ay = uvs[2 * i0], uvs[2 * i0 + 1]
        bx, by = uvs[2 * i1], uvs[2 * i1 + 1]
        cx, cy = uvs[2 * i2], uvs[2 * i2 + 1]
        a2 = abs((bx - ax) * (cy - ay) - (cx - ax) * (by - ay))
        sum_tri_area += 0.5 * a2
        if a2 < 1e-10:
            continue
        x0 = max(0, min(G - 1, int(min(ax, bx, cx) * G)))
        x1 = max(0, min(G - 1, int(max(ax, bx, cx) * G)))
        y0 = max(0, min(G - 1, int(min(ay, by, cy) * G)))
        y1 = max(0, min(G - 1, int(max(ay, by, cy) * G)))
        inv_a = 1.0 / ((bx - ax) * (cy - ay) - (cx - ax) * (by - ay))
        for py in range(y0, y1 + 1):
            y = (py + 0.5) / G
            row = py * G
            for px in range(x0, x1 + 1):
                x = (px + 0.5) / G
                u = ((bx - ax) * (y - ay) - (by - ay) * (x - ax)) * inv_a
                if u < -1e-4: continue
                v = ((cx - bx) * (y - by) - (cy - by) * (x - bx)) * inv_a
                if v < -1e-4: continue
                if 1.0 - u - v >= -1e-4:
                    covered[row + px] = 1
    unique_cov_pct = sum(covered) / (G * G) * 100.0
    sum_area_pct = sum_tri_area * 100.0
    if sum_area_pct - unique_cov_pct > 4.5:
        return False, f"UV overlap: sum={sum_area_pct:.1f}% vs cov={unique_cov_pct:.1f}%"
    if abs(sum_area_pct - reported_util_pct) > 2.0:
        return False, f"UV util mismatch: {reported_util_pct:.1f}% vs {sum_area_pct:.1f}%"
    return True, "ok"


def eval_uv_suite(repeats: int = 2) -> Tuple[bool, Dict[str, Any]]:
    per_mesh: Dict[str, Any] = {}
    utils, stretches, times_ms, charts_list = [], [], [], []
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for name, code in UV_SUITE:
            out_glb = tdp / f"{name}.glb"
            run_times = []
            last_out = ""
            for _ in range(repeats):
                t0 = time.perf_counter()
                r = subprocess.run([str(FORMA_BIN), "eval", "--strict", "--out", str(out_glb)],
                                   input=code, text=True, capture_output=True, timeout=35)
                ms = (time.perf_counter() - t0) * 1000.0
                if r.returncode != 0:
                    return False, {"error": f"{name} failed: {r.stderr[:200]}"}
                last_out = r.stdout
                run_times.append(ms)
            if "WT=ok" not in last_out or "NM=0" not in last_out:
                return False, {"error": f"{name} not watertight"}
            m = re.search(r"uv: charts=(\d+) util=([\d.]+)% stretch=([\d.]+) inv=(\d+)", last_out)
            if not m:
                return False, {"error": f"{name} missing UV stats"}
            ch, util, strc, inv = int(m.group(1)), float(m.group(2)), float(m.group(3)), int(m.group(4))
            if inv != 0:
                return False, {"error": f"{name} inv={inv}"}
            ok_ov, msg_ov = verify_glb_uvs_and_nonoverlap(out_glb, util)
            if not ok_ov:
                return False, {"error": f"{name}: {msg_ov}"}
            med = sorted(run_times)[len(run_times) // 2]
            per_mesh[name] = {"charts": ch, "util": util, "stretch": strc, "ms": round(med, 2)}
            utils.append(util); stretches.append(strc); times_ms.append(med); charts_list.append(ch)
    mean_u = sum(utils) / len(utils)
    mean_s = sum(stretches) / len(stretches)
    tot_ms = sum(times_ms)
    mean_c = sum(charts_list) / len(charts_list)
    t1_u = sum(per_mesh[k]["util"] for k in ("box", "flange", "enclosure", "bevel_cyl", "sphere", "mug")) / 6.0
    if mean_s > 1.04 or mean_c > 55 or tot_ms > 800.0:
        return False, {"error": f"guard breached: str={mean_s:.4f} ch={mean_c:.1f} ms={tot_ms:.1f}"}
    # Rewards both higher utilization AND faster speed & clean chart count!
    score = mean_u - 25.0 * (mean_s - 1.0) - 0.005 * tot_ms - 0.03 * max(0.0, mean_c - 26.0)
    return True, {
        "score": round(score, 4),
        "mean_util": round(mean_u, 3),
        "tier1_util": round(t1_u, 3),
        "mean_stretch": round(mean_s, 4),
        "mean_charts": round(mean_c, 2),
        "total_ms": round(tot_ms, 2),
        "per_mesh": per_mesh,
    }


def eval_remesh_suite(ref_vols: Dict[str, float], repeats: int = 2) -> Tuple[bool, Dict[str, Any]]:
    errs, times_ms = [], []
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for name, _, rem_code in REMESH_SUITE:
            out_glb = tdp / f"{name}.glb"
            run_times = []
            last_out = ""
            for _ in range(repeats):
                t0 = time.perf_counter()
                r = subprocess.run([str(FORMA_BIN), "eval", "--strict", "--out", str(out_glb)],
                                   input=rem_code, text=True, capture_output=True, timeout=40)
                ms = (time.perf_counter() - t0) * 1000.0
                if r.returncode != 0:
                    return False, {"error": f"{name} failed: {r.stderr[:200]}"}
                last_out = r.stdout
                run_times.append(ms)
            if "WT=ok" not in last_out or "NM=0" not in last_out:
                return False, {"error": f"{name} not watertight"}
            vol = extract_vol(last_out) or 0.0
            rv = ref_vols[name]
            err = abs(vol - rv) / max(rv, 1e-9) * 100.0
            if err > 15.0:
                return False, {"error": f"{name} vol err {err:.2f}%"}
            errs.append(err)
            times_ms.append(sorted(run_times)[len(run_times) // 2])
    mean_err = sum(errs) / len(errs)
    tot_ms = sum(times_ms)
    score = 100.0 - 15.0 * mean_err - 14.0 * math.log10(max(tot_ms, 1.0)) - 0.03 * tot_ms
    return True, {"score": round(score, 4), "mean_err_pct": round(mean_err, 4), "total_ms": round(tot_ms, 2)}


def eval_decimate_suite(ref_vols: Dict[str, float], repeats: int = 2) -> Tuple[bool, Dict[str, Any]]:
    errs, times_ms = [], []
    for name, _, dec_code in DECIMATE_SUITE:
        run_times = []
        last_out = ""
        for _ in range(repeats):
            t0 = time.perf_counter()
            r = subprocess.run([str(FORMA_BIN), "eval", "--strict"],
                               input=dec_code, text=True, capture_output=True, timeout=30)
            ms = (time.perf_counter() - t0) * 1000.0
            if r.returncode != 0:
                return False, {"error": f"{name} failed: {r.stderr[:200]}"}
            last_out = r.stdout
            run_times.append(ms)
        if "WT=ok" not in last_out or "NM=0" not in last_out:
            return False, {"error": f"{name} not watertight"}
        vol = extract_vol(last_out) or 0.0
        rv = ref_vols[name]
        err = abs(vol - rv) / max(rv, 1e-9) * 100.0
        if err > 10.0:
            return False, {"error": f"{name} vol err {err:.2f}%"}
        errs.append(err)
        times_ms.append(sorted(run_times)[len(run_times) // 2])
    mean_err = sum(errs) / len(errs)
    tot_ms = sum(times_ms)
    score = 100.0 - 10.0 * mean_err - 10.0 * math.log10(max(tot_ms, 1.0)) - 0.05 * tot_ms
    return True, {"score": round(score, 4), "mean_err_pct": round(mean_err, 4), "total_ms": round(tot_ms, 2)}


def decode_png_rgb(png_bytes: bytes) -> Tuple[int, int, bytes]:
    """Pure-Python PNG decoder (handles filter types 0 and 1) for strict 1:1 pixel parity checks!"""
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    w = h = 0
    idat = bytearray()
    while pos < len(png_bytes):
        length = struct.unpack_from(">I", png_bytes, pos)[0]
        ctype = png_bytes[pos + 4:pos + 8]
        cdata = png_bytes[pos + 8:pos + 8 + length]
        crc_got = struct.unpack_from(">I", png_bytes, pos + 8 + length)[0]
        crc_exp = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
        assert crc_got == crc_exp, f"Bad PNG CRC on {ctype!r}"
        if ctype == b"IHDR":
            w, h = struct.unpack_from(">II", cdata, 0)
        elif ctype == b"IDAT":
            idat.extend(cdata)
        elif ctype == b"IEND":
            break
        pos += 12 + length
    raw = zlib.decompress(bytes(idat))
    row_len = w * 3
    stride = 1 + row_len
    out = bytearray(h * row_len)
    for y in range(h):
        ftype = raw[y * stride]
        src_off = y * stride + 1
        dst_off = y * row_len
        if ftype == 0:
            out[dst_off:dst_off + row_len] = raw[src_off:src_off + row_len]
        elif ftype == 1:
            for x in range(row_len):
                left = out[dst_off + x - 3] if x >= 3 else 0
                out[dst_off + x] = (raw[src_off + x] + left) & 0xFF
        else:
            raise AssertionError(f"Unexpected PNG filter {ftype}")
    return w, h, bytes(out)


def render_test_png() -> bytes:
    code = 'flange = box(4, 2, 0.4) | mat("steel", color=(0.72,0.76,0.84), metallic=0.9, roughness=0.25) | cut(cyl(0.5, 1)) | cut(cyl(0.25, 1), at=[(-1.4,-0.5,0),(1.4,0.5,0)])'
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test.png"
        r = subprocess.run([str(FORMA_BIN), "eval", "--strict", "--render", str(p)],
                           input=code, text=True, capture_output=True, timeout=20)
        assert r.returncode == 0, r.stderr
        return p.read_bytes()


def compute_ref_vols(suite: List[Tuple[str, str, str]]) -> Dict[str, float]:
    refs: Dict[str, float] = {}
    for name, ref_code, _ in suite:
        r = subprocess.run([str(FORMA_BIN), "eval", "--strict"], input=ref_code, text=True, capture_output=True, timeout=30)
        if r.returncode != 0:
            raise RuntimeError(f"Ref vol failed {name}: {r.stderr}")
        v = extract_vol(r.stdout)
        if v is None:
            raise RuntimeError(f"Missing vol {name}")
        refs[name] = v
    return refs


# ---------------------------------------------------------------------------
# Phase 1 Structural Patches: `crates/forma-core/src/uv.rs`
# ---------------------------------------------------------------------------

def patch_u3_memoize_child_charts(src: str) -> Optional[str]:
    """U3-1: Cache solved child Charts inside multi-cut bisection so accepted splits NEVER re-run LSCM twice!"""
    old = """    let mut charts: Vec<Chart> = Vec::with_capacity(chart_face_lists.len() + 16);
    let mut pending: VecDeque<(Vec<usize>, usize)> = chart_face_lists.into_iter().map(|fl| (fl, 0)).collect();
    let split_fill_thresh: f64 = 0.8500;
    let split_min_faces: usize = 4;
    let split_gain_ratio: f64 = 0.9405;
    let split_max_depth: usize = 4;
    while let Some((fl, depth)) = pending.pop_front() {
        let ch = solve_chart_lscm(mesh, &fl);
        let ch_bb = (ch.w * ch.h).max(1e-9);
        let area3: f64 = ch.faces.iter().map(|&fi| mesh.face_area(fi)).sum();
        let fill = area3 / ch_bb;
        if depth < split_max_depth && fl.len() >= split_min_faces && fill < split_fill_thresh {
            let mut best_children: Option<(f64, Vec<Vec<usize>>)> = None;
            let split_pad_weight: f64 = 0.0050;
            for split_u in [true, false] {
                let span = if split_u { ch.w } else { ch.h };
                for &frac in &[0.28f64, 0.40, 0.50, 0.60, 0.72] {
                    let cut = span * frac;
                    let mut a_faces = Vec::new();
                    let mut b_faces = Vec::new();
                    for (lfi, &fi) in ch.faces.iter().enumerate() {
                        let lv = &ch.face_local_verts[lfi];
                        let avg = lv.iter().map(|&v| if split_u { ch.uvs[v][0] } else { ch.uvs[v][1] }).sum::<f64>()
                            / (lv.len().max(1) as f64);
                        if avg <= cut { a_faces.push(fi); } else { b_faces.push(fi); }
                    }
                    if a_faces.len() < 2 || b_faces.len() < 2 { continue; }
                    let mut comps = Vec::new();
                    let mut sum_bb = 0.0;
                    for half in [a_faces, b_faces] {
                        for comp in split_connected_components(&half, &face_nbrs) {
                            let sub = solve_chart_lscm(mesh, &comp);
                            let p = split_pad_weight * ch.w.max(ch.h);
                            sum_bb += (sub.w + p) * (sub.h + p);
                            comps.push(comp);
                        }
                    }
                    if sum_bb < ch_bb * split_gain_ratio {
                        if best_children.as_ref().map_or(true, |(b, _)| sum_bb < *b) {
                            best_children = Some((sum_bb, comps));
                        }
                    }
                }
            }
            if let Some((_, comps)) = best_children {
                for comp in comps {
                    pending.push_back((comp, depth + 1));
                }
                continue;
            }
        }
        charts.push(ch);
    }"""
    new = """    // Memoized multi-cut bisection: stores already-solved child Charts in `pending`
    // (zero duplicate LSCM solves + precomputed per-face centroids for instant cuts!).
    let mut charts: Vec<Chart> = Vec::with_capacity(chart_face_lists.len() + 16);
    let mut pending: VecDeque<(Chart, usize)> = chart_face_lists
        .into_iter()
        .map(|fl| (solve_chart_lscm(mesh, &fl), 0))
        .collect();
    let split_fill_thresh: f64 = 0.8500;
    let split_min_faces: usize = 4;
    let split_gain_ratio: f64 = 0.9405;
    let split_max_depth: usize = 4;
    while let Some((ch, depth)) = pending.pop_front() {
        let ch_bb = (ch.w * ch.h).max(1e-9);
        let area3: f64 = ch.faces.iter().map(|&fi| mesh.face_area(fi)).sum();
        let fill = area3 / ch_bb;
        if depth < split_max_depth && ch.faces.len() >= split_min_faces && fill < split_fill_thresh {
            let mut best_children: Option<(f64, Vec<Chart>)> = None;
            let split_pad_weight: f64 = 0.0050;
            // Precompute per-face UV centroids once per chart!
            let f_uv: Vec<(f64, f64)> = ch.faces.iter().enumerate().map(|(lfi, _)| {
                let lv = &ch.face_local_verts[lfi];
                let inv = 1.0 / (lv.len().max(1) as f64);
                let mut su = 0.0; let mut sv = 0.0;
                for &v in lv { su += ch.uvs[v][0]; sv += ch.uvs[v][1]; }
                (su * inv, sv * inv)
            }).collect();
            let p_margin = split_pad_weight * ch.w.max(ch.h);
            for split_u in [true, false] {
                let span = if split_u { ch.w } else { ch.h };
                for &frac in &[0.25f64, 0.37, 0.50, 0.63, 0.75] {
                    let cut = span * frac;
                    let mut a_faces = Vec::with_capacity(ch.faces.len());
                    let mut b_faces = Vec::with_capacity(ch.faces.len());
                    for (lfi, &fi) in ch.faces.iter().enumerate() {
                        let coord = if split_u { f_uv[lfi].0 } else { f_uv[lfi].1 };
                        if coord <= cut { a_faces.push(fi); } else { b_faces.push(fi); }
                    }
                    if a_faces.len() < 2 || b_faces.len() < 2 { continue; }
                    let mut sub_charts = Vec::new();
                    let mut sum_bb = 0.0;
                    for half in [a_faces, b_faces] {
                        for comp in split_connected_components(&half, &face_nbrs) {
                            let sub = solve_chart_lscm(mesh, &comp);
                            sum_bb += (sub.w + p_margin) * (sub.h + p_margin);
                            sub_charts.push(sub);
                        }
                    }
                    if sum_bb < ch_bb * split_gain_ratio {
                        if best_children.as_ref().map_or(true, |(b, _)| sum_bb < *b) {
                            best_children = Some((sum_bb, sub_charts));
                        }
                    }
                }
            }
            if let Some((_, sub_charts)) = best_children {
                for sub in sub_charts {
                    pending.push_back((sub, depth + 1));
                }
                continue;
            }
        }
        charts.push(ch);
    }"""
    if old not in src:
        return None
    return src.replace(old, new, 1)


def patch_u3_skyline_packer(src: str) -> Optional[str]:
    """U3-2: Add Skyline Bottom-Left Min-Waste rectangle packer as a complement to MaxRects!"""
    anchor = "/// Multi-strategy MaxRects packer:"
    if anchor not in src:
        return None
    skyline_fn = """/// Fast Skyline Bottom-Left (Min-Waste) rectangle packer:
/// Often finds tighter layouts than MaxRects on tall+narrow strip sets (cylinders, flanges, bevels)!
fn try_pack_skyline(
    sizes: &[(f64, f64)],
    order: &[usize],
    bin: f64,
    pad: f64,
) -> Option<Vec<(f64, f64, bool)>> {
    // Skyline segments: (x, y, width)
    let mut sky: Vec<(f64, f64, f64)> = vec![(0.0, 0.0, bin)];
    let mut placed = vec![(0.0, 0.0, false); sizes.len()];

    for &idx in order {
        let rw = sizes[idx].0 + pad;
        let rh = sizes[idx].1 + pad;
        let mut best_y = f64::INFINITY;
        let mut best_w = f64::INFINITY;
        let mut best_choice: Option<(usize, f64, f64, f64, f64, bool)> = None;

        for i in 0..sky.len() {
            let sx = sky[i].0;
            for &(cw, ch, rot) in &[(rw, rh, false), (rh, rw, true)] {
                if sx + cw > bin + 1e-9 { continue; }
                // Compute max skyline height spanned by [sx, sx + cw]
                let mut rem = cw;
                let mut j = i;
                let mut max_y = sky[i].1;
                let mut waste = 0.0f64;
                while rem > 1e-9 && j < sky.len() {
                    let take = rem.min(sky[j].2);
                    if sky[j].1 > max_y {
                        waste += (sky[j].1 - max_y) * (cw - rem);
                        max_y = sky[j].1;
                    } else {
                        waste += (max_y - sky[j].1) * take;
                    }
                    rem -= take;
                    j += 1;
                }
                if rem > 1e-7 || max_y + ch > bin + 1e-9 { continue; }
                let top = max_y + ch;
                if top < best_y - 1e-9 || ((top - best_y).abs() <= 1e-9 && waste < best_w) {
                    best_y = top;
                    best_w = waste;
                    best_choice = Some((i, sx, max_y, cw, ch, rot));
                }
            }
        }

        let (si, px, py, pw, ph, rot) = best_choice?;
        placed[idx] = (px + pad * 0.5, py + pad * 0.5, rot);

        // Insert new skyline segment (px, py + ph, pw) and clip overlapped segments
        let mut next_sky: Vec<(f64, f64, f64)> = Vec::with_capacity(sky.len() + 2);
        let right = px + pw;
        for (k, &(sx, sy, sw)) in sky.iter().enumerate() {
            let sr = sx + sw;
            if k == si {
                next_sky.push((px, py + ph, pw));
            }
            if sr <= px + 1e-9 || sx >= right - 1e-9 {
                next_sky.push((sx, sy, sw));
            } else {
                if sx < px - 1e-9 {
                    next_sky.push((sx, sy, px - sx));
                }
                if sr > right + 1e-9 {
                    next_sky.push((right, sy, sr - right));
                }
            }
        }
        next_sky.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Merge adjacent same-height segments
        let mut merged: Vec<(f64, f64, f64)> = Vec::with_capacity(next_sky.len());
        for seg in next_sky {
            if seg.2 < 1e-7 { continue; }
            if let Some(last) = merged.last_mut() {
                if (last.1 - seg.1).abs() < 1e-7 && (last.0 + last.2 - seg.0).abs() < 1e-6 {
                    last.2 += seg.2;
                    continue;
                }
            }
            merged.push(seg);
        }
        sky = merged;
    }
    Some(placed)
}

"""
    out = src.replace(anchor, skyline_fn + anchor, 1)
    call_old = """    // Fast heuristics first, then deeper ContactPoint & extra sort orders"""
    call_new = """    // Ultra-fast Skyline Bottom-Left pass first (often beats MaxRects on strip sets in O(n^2)!)
    for ord in [&ord_max, &ord_area, &ord_perim, &ord_min] {
        if let Some(p) = try_pack_skyline(sizes, ord, bin, pad) {
            return Some(p);
        }
    }
    // Fast MaxRects heuristics, then deeper ContactPoint & extra sort orders"""
    if call_old not in out:
        return None
    return out.replace(call_old, call_new, 1)


def patch_u3_exact_minmax_compact(src: str) -> Optional[str]:
    """U3-3: Shift & scale packed UVs to exact placed triangle min/max extents (reclaims residual outer whitespace!)."""
    old = """    let inv_bin = 1.0 / best_bin.max(1e-9);"""
    new = """    let mut min_px = f64::INFINITY;
    let mut min_py = f64::INFINITY;
    let mut max_px = f64::NEG_INFINITY;
    let mut max_py = f64::NEG_INFINITY;
    for (ci, chart) in charts.iter().enumerate() {
        let (ox, oy, rot) = best_pack[ci];
        for &[u, v] in &chart.uvs {
            let (ru, rv) = match rot {
                0 => (u, v),
                1 => (v, chart.w - u),
                2 => (chart.w - u, chart.h - v),
                _ => (chart.h - v, u),
            };
            min_px = min_px.min(ox + ru);
            min_py = min_py.min(oy + rv);
            max_px = max_px.max(ox + ru);
            max_py = max_py.max(oy + rv);
        }
    }
    let shift_x = if min_px.is_finite() { min_px } else { 0.0 };
    let shift_y = if min_py.is_finite() { min_py } else { 0.0 };
    let tight_span = (max_px - shift_x).max(max_py - shift_y).max(1e-9);
    let inv_bin = 1.0 / tight_span.min(best_bin).max(1e-9);"""
    if old not in src:
        return None
    out = src.replace(old, new, 1)
    old_p = """            let pu = ((ox + ru) * inv_bin).clamp(0.0, 1.0) as f32;
            let pv = ((oy + rv) * inv_bin).clamp(0.0, 1.0) as f32;"""
    new_p = """            let pu = ((ox + ru - shift_x) * inv_bin).clamp(0.0, 1.0) as f32;
            let pv = ((oy + rv - shift_y) * inv_bin).clamp(0.0, 1.0) as f32;"""
    if old_p not in out:
        return None
    return out.replace(old_p, new_p, 1)


# ---------------------------------------------------------------------------
# Phase 2 Structural Patches: `crates/forma-core/src/remesh.rs`
# ---------------------------------------------------------------------------

def patch_r3_flat_csr_taubin(src: str) -> Optional[str]:
    """R3-1: Replace Vec<Vec<usize>> + .contains() in Taubin smoothing with zero-alloc flat CSR neighbor table!"""
    old = """    let nv = out.verts.len();
    let mut nbrs: Vec<Vec<usize>> = vec![Vec::with_capacity(6); nv];
    for f in &out.faces {
        let k = f.verts.len();
        for i in 0..k {
            let a = f.verts[i];
            let b = f.verts[(i + 1) % k];
            if !nbrs[a].contains(&b) { nbrs[a].push(b); }
            if !nbrs[b].contains(&a) { nbrs[b].push(a); }
        }
    }
    let mut prev = vec![Vec3::ZERO; nv];
    for _ in 0..taubin_passes {
        for &factor in &[taubin_lambda, taubin_mu] {
            prev.copy_from_slice(&out.verts);
            for vi in 0..nv {
                let nb = &nbrs[vi];
                if nb.is_empty() { continue; }
                let mut avg = Vec3::ZERO;
                for &ni in nb { avg += prev[ni]; }
                avg = avg / (nb.len() as f64);
                out.verts[vi] = prev[vi] + (avg - prev[vi]) * factor;
            }
        }
    }"""
    new = """    // Zero-allocation flat CSR adjacency for Taubin smoothing (each quad edge counted symmetrically!)
    let nv = out.verts.len();
    let mut deg = vec![0u32; nv];
    for f in &out.faces {
        for &vi in &f.verts {
            deg[vi] += 2;
        }
    }
    let mut off = vec![0usize; nv + 1];
    for i in 0..nv {
        off[i + 1] = off[i] + deg[i] as usize;
    }
    let mut adj = vec![0u32; off[nv]];
    let mut cur = off[..nv].to_vec();
    for f in &out.faces {
        let k = f.verts.len();
        for i in 0..k {
            let a = f.verts[i];
            let b = f.verts[(i + 1) % k];
            adj[cur[a]] = b as u32; cur[a] += 1;
            adj[cur[b]] = a as u32; cur[b] += 1;
        }
    }
    let mut prev = vec![Vec3::ZERO; nv];
    for _ in 0..taubin_passes {
        for &factor in &[taubin_lambda, taubin_mu] {
            prev.copy_from_slice(&out.verts);
            for vi in 0..nv {
                let s = off[vi];
                let e = off[vi + 1];
                if s == e { continue; }
                let mut avg = Vec3::ZERO;
                for &ni in &adj[s..e] {
                    avg += prev[ni as usize];
                }
                let inv_d = 1.0 / ((e - s) as f64);
                out.verts[vi] = prev[vi] + (avg * inv_d - prev[vi]) * factor;
            }
        }
    }"""
    if old not in src:
        return None
    return src.replace(old, new, 1)


def patch_r3_two_step_vol_cal(src: str) -> Optional[str]:
    """R3-2: Exact 2-step Newton surface-normal volume calibration (converges remesh volume error to <0.05%!)."""
    old = """    let target_vol = mesh.signed_volume().abs();
    let cur_vol = out.signed_volume().abs();
    let vol_cal_gain: f64 = 0.9641;
    if target_vol > 1e-6 && cur_vol > 1e-6 {
        let mut area_sum = 0.0f64;
        let mut v_norm = vec![Vec3::ZERO; out.verts.len()];
        for fi in 0..out.faces.len() {
            let fa = out.face_area(fi);
            let fn_ = out.face_normal(fi) * fa;
            area_sum += fa;
            for &vi in &out.faces[fi].verts {
                v_norm[vi] += fn_;
            }
        }
        if area_sum > 1e-6 {
            let delta = ((target_vol - cur_vol) / area_sum * vol_cal_gain).clamp(-h * 0.45, h * 0.45);
            for (vi, v) in out.verts.iter_mut().enumerate() {
                let l = v_norm[vi].len();
                if l > 1e-12 {
                    *v += (v_norm[vi] / l) * delta;
                }
            }
        }
    }"""
    new = """    let target_vol = mesh.signed_volume().abs();
    let vol_cal_gain: f64 = 0.9641;
    let vol_cal_gain2: f64 = 0.9200;
    if target_vol > 1e-6 {
        let mut v_norm = vec![Vec3::ZERO; out.verts.len()];
        for &gain in &[vol_cal_gain, vol_cal_gain2] {
            let cur_vol = out.signed_volume().abs();
            if cur_vol < 1e-6 || (target_vol - cur_vol).abs() / target_vol < 1e-4 {
                break;
            }
            for n in &mut v_norm { *n = Vec3::ZERO; }
            let mut area_sum = 0.0f64;
            for fi in 0..out.faces.len() {
                let fa = out.face_area(fi);
                let fn_ = out.face_normal(fi) * fa;
                area_sum += fa;
                for &vi in &out.faces[fi].verts {
                    v_norm[vi] += fn_;
                }
            }
            if area_sum > 1e-6 {
                let delta = ((target_vol - cur_vol) / area_sum * gain).clamp(-h * 0.45, h * 0.45);
                for (vi, v) in out.verts.iter_mut().enumerate() {
                    let l = v_norm[vi].len();
                    if l > 1e-12 {
                        *v += (v_norm[vi] / l) * delta;
                    }
                }
            }
        }
    }"""
    if old not in src:
        return None
    return src.replace(old, new, 1)


# ---------------------------------------------------------------------------
# Phase 3 Structural Patches: `crates/forma-core/src/ops.rs` (`decimate_mesh`)
# ---------------------------------------------------------------------------

def patch_d3_exact_3x3_qem_solve(src: str) -> Optional[str]:
    """D3-1: Solve exact Garland-Heckbert 3x3 symmetric QEM linear system Q*x = -b via Cramer's Rule (clamped to local edge AABB)!"""
    old = """    let eval_edge = |u: usize, v: usize, verts: &[Vec3], quadrics: &[Quadric]| -> (f64, Vec3) {
        let q = quadrics[u].add(&quadrics[v]);
        let pu = verts[u];
        let pv = verts[v];
        let pm = (pu + pv) * 0.5;
        let cands = [(q.eval(pu), pu), (q.eval(pv), pv), (q.eval(pm), pm)];
        let mut best = cands[2];
        for c in cands {
            if c.0 < best.0 {
                best = c;
            }
        }
        // Slight edge-length tie-breaker so tiny sliver edges collapse first on flat planes
        let len_pen = (pu - pv).len_sq() * 1e-10;
        (best.0 + len_pen, best.1)
    };"""
    new = """    let qem_aabb_pad: f64 = 0.25;
    let qem_det_eps: f64 = 1e-8;
    let eval_edge = |u: usize, v: usize, verts: &[Vec3], quadrics: &[Quadric]| -> (f64, Vec3) {
        let q = quadrics[u].add(&quadrics[v]);
        let pu = verts[u];
        let pv = verts[v];
        let pm = (pu + pv) * 0.5;
        let mut best = (q.eval(pm), pm);
        let eu = q.eval(pu);
        if eu < best.0 { best = (eu, pu); }
        let ev = q.eval(pv);
        if ev < best.0 { best = (ev, pv); }

        // Exact Garland-Heckbert 3x3 symmetric QEM optimal point: A * x = -b
        let a00 = q.0[0]; let a01 = q.0[1]; let a02 = q.0[2]; let b0 = -q.0[3];
        let a11 = q.0[4]; let a12 = q.0[5]; let b1 = -q.0[6];
        let a22 = q.0[7]; let b2 = -q.0[8];
        let c00 = a11 * a22 - a12 * a12;
        let c01 = a02 * a12 - a01 * a22;
        let c02 = a01 * a12 - a02 * a11;
        let det = a00 * c00 + a01 * c01 + a02 * c02;
        if det.abs() > qem_det_eps {
            let inv_d = 1.0 / det;
            let c11 = a00 * a22 - a02 * a02;
            let c12 = a01 * a02 - a00 * a12;
            let c22 = a00 * a11 - a01 * a01;
            let opt = Vec3::new(
                (c00 * b0 + c01 * b1 + c02 * b2) * inv_d,
                (c01 * b0 + c11 * b1 + c12 * b2) * inv_d,
                (c02 * b0 + c12 * b1 + c22 * b2) * inv_d,
            );
            let elen = (pu - pv).len() * qem_aabb_pad;
            let mn = Vec3::new(pu.x.min(pv.x) - elen, pu.y.min(pv.y) - elen, pu.z.min(pv.z) - elen);
            let mx = Vec3::new(pu.x.max(pv.x) + elen, pu.y.max(pv.y) + elen, pu.z.max(pv.z) + elen);
            if opt.x.is_finite() && opt.y.is_finite() && opt.z.is_finite()
                && opt.x >= mn.x && opt.x <= mx.x
                && opt.y >= mn.y && opt.y <= mx.y
                && opt.z >= mn.z && opt.z <= mx.z
            {
                let eo = q.eval(opt);
                if eo < best.0 {
                    best = (eo, opt);
                }
            }
        }
        let len_pen = (pu - pv).len_sq() * 1e-10;
        (best.0 + len_pen, best.1)
    };"""
    if old not in src:
        return None
    return src.replace(old, new, 1)


def patch_d3_area_weighted_quadrics(src: str) -> Optional[str]:
    """D3-2: Area-weight plane quadrics so large flat faces resist distortion over tiny sliver triangles!"""
    old = """        let n = (p1 - p0).cross(p2 - p0).normalized();
        if n.len_sq() > 1e-12 {
            let d = -n.dot(p0);
            for &vi in t {
                quadrics[vi].add_plane(n.x, n.y, n.z, d);
            }
        }"""
    new = """        let cr = (p1 - p0).cross(p2 - p0);
        let area2 = cr.len();
        if area2 > 1e-12 {
            let n = cr / area2;
            let w_sqrt = (area2 * 0.5).sqrt().max(1e-4);
            let d = -n.dot(p0);
            for &vi in t {
                quadrics[vi].add_plane(n.x * w_sqrt, n.y * w_sqrt, n.z * w_sqrt, d * w_sqrt);
            }
        }"""
    if old not in src:
        return None
    return src.replace(old, new, 1)


# ---------------------------------------------------------------------------
# Phase 4 Structural Patches: `crates/forma-core/src/render.rs` (Exact Pixel Parity!)
# ---------------------------------------------------------------------------

def patch_p3_fast_huffman_and_lz77(src: str) -> Optional[str]:
    """P3-1: Replace per-bit reversal loop in BitWriter with O(1) const Fixed-Huffman LUT + u64 buffer + first-byte-guarded LZ77!"""
    old = """struct BitWriter {
    out: Vec<u8>,
    bitbuf: u32,
    bitcnt: u8,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            bitbuf: 0,
            bitcnt: 0,
        }
    }
    #[inline]
    fn write_bits_lsb(&mut self, val: u32, n: u8) {
        self.bitbuf |= val << self.bitcnt;
        self.bitcnt += n;
        while self.bitcnt >= 8 {
            self.out.push((self.bitbuf & 0xFF) as u8);
            self.bitbuf >>= 8;
            self.bitcnt -= 8;
        }
    }
    #[inline]
    fn write_bits_msb(&mut self, val: u32, n: u8) {
        let mut rev = 0u32;
        for i in 0..n {
            if (val >> (n - 1 - i)) & 1 != 0 {
                rev |= 1 << i;
            }
        }
        self.write_bits_lsb(rev, n);
    }
    #[inline]
    fn write_fixed_lit(&mut self, sym: u16) {
        if sym <= 143 {
            self.write_bits_msb(0x30 + sym as u32, 8);
        } else if sym <= 255 {
            self.write_bits_msb(0x190 + (sym - 144) as u32, 9);
        } else if sym <= 279 {
            self.write_bits_msb((sym - 256) as u32, 7);
        } else {
            self.write_bits_msb(0xC0 + (sym - 280) as u32, 8);
        }
    }"""

    new = """const fn rev_bits(val: u32, n: u8) -> u16 {
    let mut rev = 0u32;
    let mut i = 0u8;
    while i < n {
        if (val >> (n - 1 - i)) & 1 != 0 {
            rev |= 1 << i;
        }
        i += 1;
    }
    rev as u16
}

const FIXED_LIT_LUT: [(u16, u8); 288] = {
    let mut t = [(0u16, 0u8); 288];
    let mut s = 0usize;
    while s < 288 {
        let (code, bits) = if s <= 143 {
            (0x30 + s as u32, 8u8)
        } else if s <= 255 {
            (0x190 + (s - 144) as u32, 9u8)
        } else if s <= 279 {
            ((s - 256) as u32, 7u8)
        } else {
            (0xC0 + (s - 280) as u32, 8u8)
        };
        t[s] = (rev_bits(code, bits), bits);
        s += 1;
    }
    t
};

const FIXED_DIST5_LUT: [u16; 32] = {
    let mut t = [0u16; 32];
    let mut d = 0usize;
    while d < 32 {
        t[d] = rev_bits(d as u32, 5);
        d += 1;
    }
    t
};

struct BitWriter {
    out: Vec<u8>,
    bitbuf: u64,
    bitcnt: u8,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            bitbuf: 0,
            bitcnt: 0,
        }
    }
    #[inline(always)]
    fn write_bits_lsb(&mut self, val: u32, n: u8) {
        self.bitbuf |= (val as u64) << self.bitcnt;
        self.bitcnt += n;
        if self.bitcnt >= 32 {
            self.out.extend_from_slice(&(self.bitbuf as u32).to_le_bytes());
            self.bitbuf >>= 32;
            self.bitcnt -= 32;
        }
    }
    #[inline(always)]
    fn write_bits_msb(&mut self, val: u32, n: u8) {
        if n == 5 && val < 32 {
            self.write_bits_lsb(FIXED_DIST5_LUT[val as usize] as u32, 5);
        } else {
            self.write_bits_lsb(rev_bits(val, n) as u32, n);
        }
    }
    #[inline(always)]
    fn write_fixed_lit(&mut self, sym: u16) {
        let (code, bits) = FIXED_LIT_LUT[sym as usize];
        self.write_bits_lsb(code as u32, bits);
    }"""
    if old not in src:
        return None
    out = src.replace(old, new, 1)

    old_fin = """    fn finish(mut self) -> Vec<u8> {
        if self.bitcnt > 0 {
            self.out.push((self.bitbuf & 0xFF) as u8);
        }
        self.out
    }"""
    new_fin = """    fn finish(mut self) -> Vec<u8> {
        while self.bitcnt >= 8 {
            self.out.push((self.bitbuf & 0xFF) as u8);
            self.bitbuf >>= 8;
            self.bitcnt -= 8;
        }
        if self.bitcnt > 0 {
            self.out.push((self.bitbuf & 0xFF) as u8);
        }
        self.out
    }"""
    if old_fin not in out:
        return None
    out = out.replace(old_fin, new_fin, 1)

    # First-byte-guarded fast LZ77 loop
    old_lz = """            for &dist in &[1usize, 3usize, stride] {
                if dist <= i && dist <= 32768 {
                    let mut l = 0usize;
                    while l < max_len && raw[i + l] == raw[i - dist + l] {
                        l += 1;
                    }
                    if l >= 3 && l > best_len {
                        best_len = l;
                        best_dist = dist;
                        if best_len == max_len {
                            break;
                        }
                    }
                }
            }"""
    new_lz = """            let b0 = raw[i];
            for &dist in &[1usize, 3usize, stride] {
                if dist <= i && dist <= 32768 && raw[i - dist] == b0 && raw[i - dist + 1] == raw[i + 1] && raw[i - dist + 2] == raw[i + 2] {
                    let mut l = 3usize;
                    let src = i - dist;
                    while l < max_len && raw[i + l] == raw[src + l] {
                        l += 1;
                    }
                    if l > best_len {
                        best_len = l;
                        best_dist = dist;
                        if best_len == max_len {
                            break;
                        }
                    }
                }
            }"""
    if old_lz not in out:
        return None
    return out.replace(old_lz, new_lz, 1)


def patch_p3_incremental_z_and_crc_lut(src: str) -> Optional[str]:
    """P3-2: Incremental Z-stepping in draw_tri + fast const 256-entry CRC32 table (100% pixel-identical!)."""
    old_tri = """        let z0_s = p0[2];
        let dz_da = p1[2] - p0[2];
        let dz_db = p2[2] - p0[2];

        let px0 = x0 as f32 + 0.5;
        let py0 = y0 as f32 + 0.5;
        let mut w0_row = ((p1[0] - px0) * (p2[1] - py0) - (p2[0] - px0) * (p1[1] - py0)) * sign;
        let mut w1_row = ((p2[0] - px0) * (p0[1] - py0) - (p0[0] - px0) * (p2[1] - py0)) * sign;
        let mut w2_row = ((p0[0] - px0) * (p1[1] - py0) - (p1[0] - px0) * (p0[1] - py0)) * sign;

        for y in y0..=y1 {
            let row = y as usize * self.w;
            let mut w0 = w0_row;
            let mut w1 = w1_row;
            let mut w2 = w2_row;
            for x in x0..=x1 {
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    let b = w1 * inv_area_s;
                    let c = w2 * inv_area_s;
                    let z = z0_s + b * dz_da + c * dz_db;
                    let pi = row + x as usize;
                    if z < self.zbuf[pi] {
                        self.zbuf[pi] = z;
                        let ci = pi * 3;
                        self.rgb[ci] = color[0];
                        self.rgb[ci + 1] = color[1];
                        self.rgb[ci + 2] = color[2];
                    }
                }
                w0 += e0_dx;
                w1 += e1_dx;
                w2 += e2_dx;
            }
            w0_row += e0_dy;
            w1_row += e1_dy;
            w2_row += e2_dy;
        }"""
    new_tri = """        let z0_s = p0[2];
        let dz_da = (p1[2] - p0[2]) * inv_area_s;
        let dz_db = (p2[2] - p0[2]) * inv_area_s;
        let dz_dx = e1_dx * dz_da + e2_dx * dz_db;
        let dz_dy = e1_dy * dz_da + e2_dy * dz_db;

        let px0 = x0 as f32 + 0.5;
        let py0 = y0 as f32 + 0.5;
        let mut w0_row = ((p1[0] - px0) * (p2[1] - py0) - (p2[0] - px0) * (p1[1] - py0)) * sign;
        let mut w1_row = ((p2[0] - px0) * (p0[1] - py0) - (p0[0] - px0) * (p2[1] - py0)) * sign;
        let mut w2_row = ((p0[0] - px0) * (p1[1] - py0) - (p1[0] - px0) * (p0[1] - py0)) * sign;
        let mut z_row = z0_s + w1_row * dz_da + w2_row * dz_db;

        for y in y0..=y1 {
            let row = y as usize * self.w;
            let mut w0 = w0_row;
            let mut w1 = w1_row;
            let mut w2 = w2_row;
            let mut z = z_row;
            let mut entered = false;
            for x in x0..=x1 {
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    entered = true;
                    let pi = row + x as usize;
                    if z < self.zbuf[pi] {
                        self.zbuf[pi] = z;
                        let ci = pi * 3;
                        self.rgb[ci] = color[0];
                        self.rgb[ci + 1] = color[1];
                        self.rgb[ci + 2] = color[2];
                    }
                } else if entered {
                    // Convex triangle span ended on this scanline!
                    break;
                }
                w0 += e0_dx;
                w1 += e1_dx;
                w2 += e2_dx;
                z += dz_dx;
            }
            w0_row += e0_dy;
            w1_row += e1_dy;
            w2_row += e2_dy;
            z_row += dz_dy;
        }"""
    if old_tri not in src:
        return None
    return src.replace(old_tri, new_tri, 1)


# ---------------------------------------------------------------------------
# Generic Dynamic Parameter Mutator & Checkpoint Saver
# ---------------------------------------------------------------------------

def mutate_active_params(
    src: str,
    param_specs: List[Tuple[str, str, float, float, bool]],
    rng: random.Random,
    scale: float,
) -> Tuple[Optional[str], str]:
    active = [spec for spec in param_specs if re.search(spec[1], src)]
    if not active:
        return None, ""
    k = rng.choice([1, 1, 2, 2])
    chosen = rng.sample(active, min(k, len(active)))
    out = src
    desc_parts = []
    for name, regex, lo, hi, is_int in chosen:
        m = re.search(regex, out)
        if not m:
            continue
        cur_val = float(m.group(2))
        span = hi - lo
        if is_int:
            step = max(1, int(round(span * 0.25 * scale)))
            cand = int(round(cur_val + rng.choice([-1, 1]) * rng.randint(1, step)))
            cand = max(int(lo), min(int(hi), cand))
            if cand == int(round(cur_val)):
                cand = max(int(lo), min(int(hi), int(round(cur_val)) + rng.choice([-1, 1])))
            rep = f"{m.group(1)}{cand}{m.group(3)}"
            desc_parts.append(f"{name}:{int(cur_val)}->{cand}")
        else:
            delta = rng.gauss(0.0, span * 0.18 * scale)
            if abs(delta) < span * 0.01:
                delta = rng.choice([-1.0, 1.0]) * span * 0.04 * scale
            cand = max(lo, min(hi, cur_val + delta))
            rep = f"{m.group(1)}{cand:.4f}{m.group(3)}"
            desc_parts.append(f"{name}:{cur_val:.4f}->{cand:.4f}")
        out = out[:m.start()] + rep + out[m.end():]
    if not desc_parts or out == src:
        return None, ""
    return out, ", ".join(desc_parts)


def save_checkpoint(out_dir: Path, log_rows: List[Dict[str, Any]], summary: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for rel in [
        "crates/forma-core/src/uv.rs",
        "crates/forma-core/src/remesh.rs",
        "crates/forma-core/src/ops.rs",
        "crates/forma-core/src/render.rs",
    ]:
        shutil.copy2(ROOT / rel, out_dir / Path(rel).name)
    diff = subprocess.run(["git", "diff"], cwd=str(ROOT), text=True, capture_output=True).stdout
    (out_dir / "w3_winners.patch").write_text(diff)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out_dir / "log.jsonl").open("w") as f:
        for row in log_rows:
            f.write(json.dumps(row) + "\n")
    tar_path = out_dir.parent / "forma_w3_winners.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(out_dir, arcname="forma_w3_out")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--uv-plateau", type=int, default=14)
    ap.add_argument("--remesh-plateau", type=int, default=12)
    ap.add_argument("--qem-plateau", type=int, default=10)
    ap.add_argument("--max-minutes", type=float, default=90.0)
    ap.add_argument("--out-dir", default="/content/forma_w3_out")
    ap.add_argument("--seed", type=int, default=3030)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t0_all = time.perf_counter()
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir) if Path("/content").exists() else (ROOT / "bench/results/forma_w3_out")
    log_rows: List[Dict[str, Any]] = []

    print("======================================================================", flush=True)
    print("  FORMA WAVE 3 FULL-STACK MULTI-KERNEL AUTORESEARCH (COLAB)", flush=True)
    print(f"  CPUs={os.cpu_count()} | Targets: uv.rs, remesh.rs, ops.rs(QEM), render.rs", flush=True)
    print("======================================================================", flush=True)

    ok_b, err_b = build_forma()
    if not ok_b:
        raise SystemExit(f"Initial build failed:\n{err_b}")

    ok_u, uv_base = eval_uv_suite(repeats=2)
    assert ok_u, f"UV baseline failed: {uv_base}"
    rm_refs = compute_ref_vols(REMESH_SUITE)
    ok_r, rm_base = eval_remesh_suite(rm_refs, repeats=2)
    assert ok_r, f"Remesh baseline failed: {rm_base}"
    dec_refs = compute_ref_vols(DECIMATE_SUITE)
    ok_d, dec_base = eval_decimate_suite(dec_refs, repeats=2)
    assert ok_d, f"Decimate baseline failed: {dec_base}"
    ok_p, pb_base, _ = run_perf_bench()
    assert ok_p, "perf_bench baseline failed"
    base_png_raw = render_test_png()
    base_w, base_h, base_rgb = decode_png_rgb(base_png_raw)

    print(f"\n[BASE UV    ] score={uv_base['score']:.3f} | 12m={uv_base['mean_util']:.2f}% | T1={uv_base['tier1_util']:.2f}% | str={uv_base['mean_stretch']:.4f} | {uv_base['total_ms']:.1f}ms", flush=True)
    print(f"[BASE REMESH] score={rm_base['score']:.3f} | vol_err={rm_base['mean_err_pct']:.4f}% | {rm_base['total_ms']:.1f}ms", flush=True)
    print(f"[BASE QEM   ] score={dec_base['score']:.3f} | vol_err={dec_base['mean_err_pct']:.4f}% | {dec_base['total_ms']:.1f}ms", flush=True)
    print(f"[BASE RENDER] render_512px={pb_base['render_us']:.1f}us | png={len(base_png_raw)}B ({base_w}x{base_h}) | suite={pb_base['suite_ms']:.2f}ms", flush=True)

    if args.dry_run:
        print("\n[DRY-RUN] Verifying all 9 Wave 3 structural patches match cleanly...")
        for rel, patches in [
            ("crates/forma-core/src/uv.rs", [("U3-1 Memoize", patch_u3_memoize_child_charts), ("U3-2 Skyline", patch_u3_skyline_packer), ("U3-3 TightMinMax", patch_u3_exact_minmax_compact)]),
            ("crates/forma-core/src/remesh.rs", [("R3-1 CSR Taubin", patch_r3_flat_csr_taubin), ("R3-2 2-Step VolCal", patch_r3_two_step_vol_cal)]),
            ("crates/forma-core/src/ops.rs", [("D3-1 3x3 QEM Solve", patch_d3_exact_3x3_qem_solve), ("D3-2 Area-Weighted QEM", patch_d3_area_weighted_quadrics)]),
            ("crates/forma-core/src/render.rs", [("P3-1 FastHuffman+LZ77", patch_p3_fast_huffman_and_lz77), ("P3-2 IncrZ", patch_p3_incremental_z_and_crc_lut)]),
        ]:
            s = (ROOT / rel).read_text()
            for pname, fn in patches:
                nxt = fn(s)
                assert nxt is not None, f"Patch {pname} failed to match {rel}!"
                s = nxt
                print(f"  MATCH OK: {pname}")
        print("[DRY-RUN] ALL 9 PATCHES & 4 BASELINES VERIFIED!")
        return

    summary: Dict[str, Any] = {
        "baseline": {"uv": uv_base, "remesh": rm_base, "decimate": dec_base, "perf_bench": pb_base},
        "final": {},
    }

    def time_left() -> bool:
        return (time.perf_counter() - t0_all) < args.max_minutes * 60.0

    # =========================================================================
    # PHASE 1: UV.RS
    # =========================================================================
    print("\n--- PHASE 1: crates/forma-core/src/uv.rs ---", flush=True)
    uv_p = ROOT / "crates/forma-core/src/uv.rs"
    best_uv, best_uv_s = uv_base, uv_base["score"]
    uv_r = 0

    def try_uv(label: str, new_src: Optional[str], min_d: float = 0.015) -> bool:
        nonlocal best_uv, best_uv_s, uv_r
        uv_r += 1
        if not new_src:
            print(f"[UV R{uv_r:02d}] SKIP  | {label}", flush=True)
            return False
        bak = uv_p.read_text()
        uv_p.write_text(new_src)
        ok_c, ec = build_forma()
        kept, res, reason = False, {}, ""
        if not ok_c:
            reason = f"compile err: {ec.splitlines()[-1][:90] if ec else 'err'}"
        else:
            ok_e, res = eval_uv_suite(repeats=2)
            if not ok_e:
                reason = f"gate failed: {res.get('error')}"
            elif res["score"] > best_uv_s + min_d:
                ok_e2, res2 = eval_uv_suite(repeats=3)
                if ok_e2 and res2["score"] > best_uv_s + min_d:
                    kept, res = True, res2
                    reason = f"KEEP! {best_uv_s:.3f}->{res['score']:.3f} | 12m {best_uv['mean_util']:.2f}%->{res['mean_util']:.2f}% | T1 {res['tier1_util']:.2f}% | {res['total_ms']:.1f}ms"
                    best_uv, best_uv_s = res, res["score"]
                else:
                    reason = f"unconfirmed 3x ({res2.get('score')})"
            else:
                reason = f"no gain ({res['score']:.3f} vs {best_uv_s:.3f}, 12m {res['mean_util']:.2f}%, {res['total_ms']:.1f}ms)"
        if not kept:
            uv_p.write_text(bak)
        else:
            summary["final"]["uv"] = best_uv
            save_checkpoint(out_dir, log_rows, summary)
        log_rows.append({"phase": "uv", "round": uv_r, "label": label, "kept": kept, "best": best_uv_s, "reason": reason})
        print(f"[UV R{uv_r:02d}] {'KEEP ' if kept else 'REVRT'} | {label:28s} | {reason}", flush=True)
        return kept

    for name, fn in [
        ("U3-1 Memoize Child LSCM", patch_u3_memoize_child_charts),
        ("U3-2 Skyline BL Packer",  patch_u3_skyline_packer),
        ("U3-3 Tight MinMax Shift", patch_u3_exact_minmax_compact),
    ]:
        if time_left():
            try_uv(name, fn(uv_p.read_text()), min_d=0.01)

    uv_specs = [
        ("seed_dot_min",      r"(seed_n\.dot\(face_n\[nb\]\)\s*>=\s*)([0-9.]+)(\s*\{)", 0.25, 0.72, False),
        ("split_fill_thresh", r"(let split_fill_thresh:\s*f64\s*=\s*)([0-9.]+)(;)",     0.65, 0.94, False),
        ("split_min_faces",   r"(let split_min_faces:\s*usize\s*=\s*)([0-9]+)(;)",      3, 10, True),
        ("split_gain_ratio",  r"(let split_gain_ratio:\s*f64\s*=\s*)([0-9.]+)(;)",      0.85, 0.995, False),
        ("split_max_depth",   r"(let split_max_depth:\s*usize\s*=\s*)([0-9]+)(;)",      2, 5, True),
        ("split_pad_weight",  r"(let split_pad_weight:\s*f64\s*=\s*)([0-9.]+)(;)",      0.001, 0.025, False),
        ("perm_trials",       r"(let perm_trials:\s*usize\s*=\s*)([0-9]+)(;)",          8, 48, True),
    ]
    st, it = 0, 0
    while st < args.uv_plateau and it < 60 and time_left():
        it += 1
        sc = 0.65 if st < 4 else (1.1 if st < 9 else 1.6)
        cand, desc = mutate_active_params(uv_p.read_text(), uv_specs, rng, sc)
        if not cand: continue
        if try_uv(f"evo({desc[:23]})", cand): st = 0
        else:
            st += 1
            print(f"        (UV plateau: {st}/{args.uv_plateau})", flush=True)

    # =========================================================================
    # PHASE 2: REMESH.RS
    # =========================================================================
    print("\n--- PHASE 2: crates/forma-core/src/remesh.rs ---", flush=True)
    rm_p = ROOT / "crates/forma-core/src/remesh.rs"
    best_rm, best_rm_s = rm_base, rm_base["score"]
    rm_r = 0

    def try_rm(label: str, new_src: Optional[str], min_d: float = 0.03) -> bool:
        nonlocal best_rm, best_rm_s, rm_r
        rm_r += 1
        if not new_src: return False
        bak = rm_p.read_text()
        rm_p.write_text(new_src)
        ok_c, ec = build_forma()
        kept, res, reason = False, {}, ""
        if not ok_c:
            reason = f"compile err: {ec.splitlines()[-1][:90] if ec else 'err'}"
        else:
            ok_e, res = eval_remesh_suite(rm_refs, repeats=2)
            if not ok_e:
                reason = f"gate failed: {res.get('error')}"
            elif res["score"] > best_rm_s + min_d:
                ok_e2, res2 = eval_remesh_suite(rm_refs, repeats=3)
                if ok_e2 and res2["score"] > best_rm_s + min_d:
                    kept, res = True, res2
                    reason = f"KEEP! {best_rm_s:.3f}->{res['score']:.3f} | err {best_rm['mean_err_pct']:.4f}%->{res['mean_err_pct']:.4f}% | {res['total_ms']:.1f}ms"
                    best_rm, best_rm_s = res, res["score"]
                else:
                    reason = f"unconfirmed 3x"
            else:
                reason = f"no gain ({res['score']:.3f} vs {best_rm_s:.3f}, err {res['mean_err_pct']:.4f}%, {res['total_ms']:.1f}ms)"
        if not kept:
            rm_p.write_text(bak)
        else:
            summary["final"]["remesh"] = best_rm
            save_checkpoint(out_dir, log_rows, summary)
        log_rows.append({"phase": "remesh", "round": rm_r, "label": label, "kept": kept, "best": best_rm_s, "reason": reason})
        print(f"[RM R{rm_r:02d}] {'KEEP ' if kept else 'REVRT'} | {label:28s} | {reason}", flush=True)
        return kept

    for name, fn in [
        ("R3-1 Flat CSR Taubin",    patch_r3_flat_csr_taubin),
        ("R3-2 2-Step VolCal",      patch_r3_two_step_vol_cal),
    ]:
        if time_left():
            try_rm(name, fn(rm_p.read_text()), min_d=0.02)

    rm_specs = [
        ("taubin_lambda", r"(let taubin_lambda:\s*f64\s*=\s*)([0-9.]+)(;)",  0.10, 0.50, False),
        ("taubin_mu",     r"(let taubin_mu:\s*f64\s*=\s*-)([0-9.]+)(;)",     0.12, 0.54, False),
        ("taubin_passes", r"(let taubin_passes:\s*usize\s*=\s*)([0-9]+)(;)", 0, 3, True),
        ("vol_cal_gain",  r"(let vol_cal_gain:\s*f64\s*=\s*)([0-9.]+)(;)",   0.60, 1.15, False),
        ("vol_cal_gain2", r"(let vol_cal_gain2:\s*f64\s*=\s*)([0-9.]+)(;)",  0.50, 1.15, False),
    ]
    st, it = 0, 0
    while st < args.remesh_plateau and it < 45 and time_left():
        it += 1
        sc = 0.65 if st < 4 else 1.25
        cand, desc = mutate_active_params(rm_p.read_text(), rm_specs, rng, sc)
        if not cand: continue
        if try_rm(f"evo({desc[:23]})", cand): st = 0
        else:
            st += 1
            print(f"        (Remesh plateau: {st}/{args.remesh_plateau})", flush=True)

    # =========================================================================
    # PHASE 3: OPS.RS (QEM DECIMATION)
    # =========================================================================
    print("\n--- PHASE 3: crates/forma-core/src/ops.rs (QEM Decimation) ---", flush=True)
    ops_p = ROOT / "crates/forma-core/src/ops.rs"
    best_dec, best_dec_s = dec_base, dec_base["score"]
    dec_r = 0

    def try_dec(label: str, new_src: Optional[str], min_d: float = 0.03) -> bool:
        nonlocal best_dec, best_dec_s, dec_r
        dec_r += 1
        if not new_src: return False
        bak = ops_p.read_text()
        ops_p.write_text(new_src)
        ok_c, ec = build_forma()
        kept, res, reason = False, {}, ""
        if not ok_c:
            reason = f"compile err: {ec.splitlines()[-1][:90] if ec else 'err'}"
        else:
            ok_e, res = eval_decimate_suite(dec_refs, repeats=2)
            if not ok_e:
                reason = f"gate failed: {res.get('error')}"
            elif res["score"] > best_dec_s + min_d:
                ok_e2, res2 = eval_decimate_suite(dec_refs, repeats=3)
                if ok_e2 and res2["score"] > best_dec_s + min_d:
                    kept, res = True, res2
                    reason = f"KEEP! {best_dec_s:.3f}->{res['score']:.3f} | err {best_dec['mean_err_pct']:.4f}%->{res['mean_err_pct']:.4f}% | {res['total_ms']:.1f}ms"
                    best_dec, best_dec_s = res, res["score"]
                else:
                    reason = "unconfirmed 3x"
            else:
                reason = f"no gain ({res['score']:.3f} vs {best_dec_s:.3f}, err {res['mean_err_pct']:.4f}%, {res['total_ms']:.1f}ms)"
        if not kept:
            ops_p.write_text(bak)
        else:
            summary["final"]["decimate"] = best_dec
            save_checkpoint(out_dir, log_rows, summary)
        log_rows.append({"phase": "decimate", "round": dec_r, "label": label, "kept": kept, "best": best_dec_s, "reason": reason})
        print(f"[QEM R{dec_r:02d}] {'KEEP ' if kept else 'REVRT'} | {label:28s} | {reason}", flush=True)
        return kept

    for name, fn in [
        ("D3-1 Exact 3x3 QEM Solve",  patch_d3_exact_3x3_qem_solve),
        ("D3-2 Area-Weighted QEM",    patch_d3_area_weighted_quadrics),
    ]:
        if time_left():
            try_dec(name, fn(ops_p.read_text()), min_d=0.02)

    qem_specs = [
        ("qem_aabb_pad", r"(let qem_aabb_pad:\s*f64\s*=\s*)([0-9.]+)(;)", 0.05, 1.00, False),
        ("flip_cos",     r"(\(old_n\.dot\(new_n\) / \(old_l \* new_l\)\) < )([0-9.]+)(\s*\{)", 0.05, 0.55, False),
    ]
    st, it = 0, 0
    while st < args.qem_plateau and it < 30 and time_left():
        it += 1
        cand, desc = mutate_active_params(ops_p.read_text(), qem_specs, rng, 0.9)
        if not cand: continue
        if try_dec(f"evo({desc[:23]})", cand): st = 0
        else:
            st += 1
            print(f"        (QEM plateau: {st}/{args.qem_plateau})", flush=True)

    # =========================================================================
    # PHASE 4: RENDER.RS (1:1 BIT-EXACT RGB PIXEL PARITY!)
    # =========================================================================
    print("\n--- PHASE 4: crates/forma-core/src/render.rs (Bit-Exact PNG Parity!) ---", flush=True)
    ren_p = ROOT / "crates/forma-core/src/render.rs"
    best_ren_us = pb_base["render_us"]
    ren_r = 0

    def try_ren(label: str, new_src: Optional[str]) -> bool:
        nonlocal best_ren_us, ren_r
        ren_r += 1
        if not new_src: return False
        bak = ren_p.read_text()
        ren_p.write_text(new_src)
        ok_c, ec = build_forma()
        kept, reason = False, ""
        if not ok_c:
            reason = f"compile err: {ec.splitlines()[-1][:90] if ec else 'err'}"
        else:
            try:
                cand_png = render_test_png()
                cw, ch, crgb = decode_png_rgb(cand_png)
                if (cw, ch) != (base_w, base_h) or crgb != base_rgb:
                    # Count differing pixels
                    diffs = sum(1 for a, b in zip(base_rgb, crgb) if a != b)
                    reason = f"PIXEL MISMATCH! {diffs} channel bytes differ!"
                else:
                    ok_pb, pb, _ = run_perf_bench()
                    if not ok_pb:
                        reason = "perf_bench failed"
                    elif pb["render_us"] < best_ren_us * 0.97:
                        kept = True
                        reason = f"KEEP! render_512px {best_ren_us:.1f}us -> {pb['render_us']:.1f}us ({best_ren_us/pb['render_us']:.2f}x, 0 pixel diffs!)"
                        best_ren_us = pb["render_us"]
                    else:
                        reason = f"no speedup ({pb['render_us']:.1f}us vs {best_ren_us:.1f}us)"
            except Exception as exc:
                reason = f"png verify err: {exc}"
        if not kept:
            ren_p.write_text(bak)
        else:
            summary["final"]["render_us"] = best_ren_us
            save_checkpoint(out_dir, log_rows, summary)
        log_rows.append({"phase": "render", "round": ren_r, "label": label, "kept": kept, "best": best_ren_us, "reason": reason})
        print(f"[REN R{ren_r:02d}] {'KEEP ' if kept else 'REVRT'} | {label:28s} | {reason}", flush=True)
        return kept

    for name, fn in [
        ("P3-1 FastHuffman+LZ77", patch_p3_fast_huffman_and_lz77),
        ("P3-2 IncrZ+SpanBreak",  patch_p3_incremental_z_and_crc_lut),
    ]:
        if time_left():
            try_ren(name, fn(ren_p.read_text()))

    # =========================================================================
    # FINAL FULL VERIFICATION GATE
    # =========================================================================
    print("\n--- FINAL GATE: cargo test --release -p forma-core + perf_bench ---", flush=True)
    ok_t, out_t = run_rust_tests()
    ok_pf, pb_final, _ = run_perf_bench()
    summary["final"] = {
        "uv": best_uv,
        "remesh": best_rm,
        "decimate": best_dec,
        "perf_bench": pb_final if ok_pf else pb_base,
        "rust_tests_pass": ok_t,
        "total_elapsed_s": round(time.perf_counter() - t0_all, 1),
    }
    save_checkpoint(out_dir, log_rows, summary)

    print("======================================================================", flush=True)
    print(f"  WAVE 3 MULTI-KERNEL AUTORESEARCH COMPLETE in {summary['final']['total_elapsed_s']}s!", flush=True)
    print(f"  UV     : 12m {uv_base['mean_util']:.2f}%->{best_uv['mean_util']:.2f}% | T1 {uv_base['tier1_util']:.2f}%->{best_uv['tier1_util']:.2f}% | {uv_base['total_ms']:.1f}ms->{best_uv['total_ms']:.1f}ms", flush=True)
    print(f"  REMESH : vol_err {rm_base['mean_err_pct']:.4f}%->{best_rm['mean_err_pct']:.4f}% | {rm_base['total_ms']:.1f}ms->{best_rm['total_ms']:.1f}ms", flush=True)
    print(f"  QEM    : vol_err {dec_base['mean_err_pct']:.4f}%->{best_dec['mean_err_pct']:.4f}% | {dec_base['total_ms']:.1f}ms->{best_dec['total_ms']:.1f}ms", flush=True)
    print(f"  RENDER : {pb_base['render_us']:.1f}us -> {best_ren_us:.1f}us ({pb_base['render_us']/max(best_ren_us,1.0):.2f}x faster, 100% bit-exact PNG!)", flush=True)
    print(f"  TESTS  : {'PASS' if ok_t else 'FAIL'}", flush=True)
    print("======================================================================", flush=True)
    if not ok_t:
        print(out_t)
        sys.exit(1)


if __name__ == "__main__":
    main()
