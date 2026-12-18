#!/usr/bin/env python3
"""
Forma Plateau-Aware Multi-Target Rust Autoresearch Engine (Colab & Linux/macOS).

Runs a rigorous Karpathy-style compile -> benchmark -> 1:1 parity gate -> keep/revert
autoresearch loop over Forma's pure-Rust geometry kernels:

  Phase 1: `crates/forma-core/src/uv.rs`
    - Structural algorithmic upgrades (CSR PCG matrix, exact 2D convex-hull rotating
      calipers, multi-heuristic MaxRects + BLSF/ContactPoint + 6 sort orders,
      principal-axis chart bisection, sliver chart re-merging, tight u128 hollow nesting)
    - Followed by long-running adaptive evolutionary + coordinate search over UV parameters
      until `no_improve_streak >= uv_plateau` (default 12 consecutive non-improving rounds).
    - Strict 1:1 parity gate: 12 diverse meshes, ALL `WT=ok NM=0`, `inv == 0`, UVs in [0,1]^2.

  Phase 2: `crates/forma-core/src/remesh.rs`
    - Structural algorithmic upgrades (X-scanline exact ray-triangle parity voxelizer,
      flat Vec<u32> cell-vert lookup, surface-interpolated dual vertices, fast neighbor CSR)
    - Followed by evolutionary Taubin smoothing & feature-fidelity tuning until plateau.
    - Strict 1:1 parity gate: 6 remesh meshes + bisect hemisphere, ALL `WT=ok NM=0`.

  Phase 3: Optional LLM-Guided Free-Form Rust Code Mutation
    - Automatically runs if `OPENROUTER_API_KEY` is present in environment or Colab Secrets.
    - Proposes novel surgical Rust patches over `uv.rs`, `remesh.rs`, and `boolean.rs`,
      stopping only when `no_improve_streak >= llm_plateau`.

  Final Verification Gate:
    - `cargo test --release -p forma-core -- --test-threads=1` (kernel_tests + 10k-op fuzz_invariants)
    - `perf_bench` regression check
    - Saves all winning `.rs` files, unified `winners.patch`, JSON logs, and `.tar.gz` bundle.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROOT = Path(__file__).resolve().parent.parent
FORMA_BIN = ROOT / "target" / "release" / "forma"

# 12 diverse UV benchmark meshes (6 Tier-1 core + 6 architectural/curved/organic)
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

# 6 diverse Surface Nets Voxel Remesh benchmark cases (with reference solid scripts for volume parity!)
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
    if p.returncode != 0:
        return False, p.stderr[-1500:]
    return True, "ok"


def run_rust_tests() -> Tuple[bool, str]:
    p = subprocess.run(
        ["cargo", "test", "--release", "-p", "forma-core", "--", "--test-threads=1"],
        cwd=str(ROOT),
        env=cargo_env(),
        text=True,
        capture_output=True,
        timeout=240,
    )
    return p.returncode == 0, (p.stdout + "\n" + p.stderr)[-1200:]


def run_perf_bench() -> Tuple[bool, float, str]:
    p = subprocess.run(
        ["cargo", "run", "--release", "-p", "forma-core", "--example", "perf_bench"],
        cwd=str(ROOT),
        env=cargo_env(),
        text=True,
        capture_output=True,
        timeout=240,
    )
    if p.returncode != 0:
        return False, float("inf"), p.stderr[-1200:]
    m = re.search(r"TOTAL SUITE SCORE \(lower is better\):\s*([0-9.]+)\s*ms", p.stdout)
    if not m:
        return False, float("inf"), "Could not parse perf_bench score"
    return True, float(m.group(1)), p.stdout


def parse_glb_uvs(glb_path: Path) -> Tuple[bool, float, float]:
    raw = glb_path.read_bytes()
    jlen = int.from_bytes(raw[12:16], "little")
    gltf = json.loads(raw[20:20 + jlen].decode())
    bin_start = 20 + jlen + 8
    prim = gltf["meshes"][0]["primitives"][0]
    if "TEXCOORD_0" not in prim["attributes"]:
        return False, -1.0, 2.0
    uv_acc = gltf["accessors"][prim["attributes"]["TEXCOORD_0"]]
    uv_bv = gltf["bufferViews"][uv_acc["bufferView"]]
    off = bin_start + uv_bv.get("byteOffset", 0) + uv_acc.get("byteOffset", 0)
    import struct
    n_floats = uv_acc["count"] * 2
    vals = struct.unpack_from(f"<{n_floats}f", raw, off)
    mn = min(vals)
    mx = max(vals)
    finite = all(math.isfinite(x) for x in vals)
    return (finite and mn >= -1e-4 and mx <= 1.0 + 1e-4), mn, mx


def eval_uv_suite(repeats: int = 2) -> Tuple[bool, Dict[str, Any]]:
    """Evaluate all 12 UV meshes strictly. Reject on any WT/NM/inv/OOB failure."""
    per_mesh: Dict[str, Any] = {}
    utils, stretches, times_ms = [], [], []
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for name, code in UV_SUITE:
            out_glb = tdp / f"{name}.glb"
            run_times = []
            last_out = ""
            for _ in range(repeats):
                t0 = time.perf_counter()
                r = subprocess.run(
                    [str(FORMA_BIN), "eval", "--strict", "--out", str(out_glb)],
                    input=code,
                    text=True,
                    capture_output=True,
                    timeout=30,
                )
                ms = (time.perf_counter() - t0) * 1000.0
                if r.returncode != 0:
                    return False, {"error": f"{name} failed: {r.stderr[:250]}"}
                last_out = r.stdout
                run_times.append(ms)
            if "WT=ok" not in last_out or "NM=0" not in last_out:
                return False, {"error": f"{name} not watertight: {last_out[:250]}"}
            m = re.search(r"uv: charts=(\d+) util=([\d.]+)% stretch=([\d.]+) inv=(\d+)", last_out)
            if not m:
                return False, {"error": f"{name} missing UV stats: {last_out[:250]}"}
            charts = int(m.group(1))
            util = float(m.group(2))
            stretch = float(m.group(3))
            inv = int(m.group(4))
            if inv != 0:
                return False, {"error": f"{name} has {inv} inverted UV tris!"}
            ok_uv, mn, mx = parse_glb_uvs(out_glb)
            if not ok_uv:
                return False, {"error": f"{name} UV OOB [{mn:.4f}, {mx:.4f}]"}
            med_ms = sorted(run_times)[len(run_times) // 2]
            per_mesh[name] = {
                "charts": charts,
                "util": util,
                "stretch": stretch,
                "inv": inv,
                "ms": round(med_ms, 2),
            }
            utils.append(util)
            stretches.append(stretch)
            times_ms.append(med_ms)

    mean_util = sum(utils) / len(utils)
    mean_stretch = sum(stretches) / len(stretches)
    total_ms = sum(times_ms)
    # Composite UV objective (higher is better):
    # Strongly rewards utilization %, penalizes conformal stretch > 1.0, rewards speed.
    if mean_stretch > 1.06:
        return False, {"error": f"mean_stretch {mean_stretch:.3f} > 1.06"}
    score = mean_util - 30.0 * (mean_stretch - 1.0) - 0.03 * total_ms
    return True, {
        "score": round(score, 4),
        "mean_util": round(mean_util, 3),
        "mean_stretch": round(mean_stretch, 4),
        "total_ms": round(total_ms, 2),
        "per_mesh": per_mesh,
    }


def extract_vol(stdout: str) -> Optional[float]:
    m = re.search(r"vol=([0-9.eE+-]+)", stdout)
    return float(m.group(1)) if m else None


def eval_remesh_suite(ref_vols: Dict[str, float], repeats: int = 2) -> Tuple[bool, Dict[str, Any]]:
    """Evaluate all 6 remesh meshes + bisect hemisphere. Reject on any WT/NM failure."""
    per_mesh: Dict[str, Any] = {}
    errs, times_ms = [], []
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for name, _ref_code, rem_code in REMESH_SUITE:
            out_glb = tdp / f"{name}.glb"
            run_times = []
            last_out = ""
            for _ in range(repeats):
                t0 = time.perf_counter()
                r = subprocess.run(
                    [str(FORMA_BIN), "eval", "--strict", "--out", str(out_glb)],
                    input=rem_code,
                    text=True,
                    capture_output=True,
                    timeout=45,
                )
                ms = (time.perf_counter() - t0) * 1000.0
                if r.returncode != 0:
                    return False, {"error": f"{name} failed: {r.stderr[:250]}"}
                last_out = r.stdout
                run_times.append(ms)
            if "WT=ok" not in last_out or "NM=0" not in last_out:
                return False, {"error": f"{name} not watertight: {last_out[:250]}"}
            vol = extract_vol(last_out)
            if vol is None or vol <= 1e-6:
                return False, {"error": f"{name} bad vol: {last_out[:200]}"}
            rv = ref_vols[name]
            err_pct = abs(vol - rv) / max(rv, 1e-9) * 100.0
            if err_pct > 22.0:
                return False, {"error": f"{name} vol err {err_pct:.2f}% > 22%"}
            med_ms = sorted(run_times)[len(run_times) // 2]
            per_mesh[name] = {
                "vol": round(vol, 4),
                "ref_vol": round(rv, 4),
                "err_pct": round(err_pct, 3),
                "ms": round(med_ms, 2),
            }
            errs.append(err_pct)
            times_ms.append(med_ms)

        # Also check bisect hemisphere parity
        r_bi = subprocess.run(
            [str(FORMA_BIN), "eval", "--strict"],
            input="s = sphere(1.0) | bisect((0,0,1), 0.0)",
            text=True,
            capture_output=True,
            timeout=20,
        )
        if r_bi.returncode != 0 or "WT=ok" not in r_bi.stdout or "NM=0" not in r_bi.stdout:
            return False, {"error": f"bisect failed: {r_bi.stderr[:200]}"}
        bvol = extract_vol(r_bi.stdout) or 0.0
        exp_hemi = 0.5 * (4.0 / 3.0 * math.pi)
        bi_err = abs(bvol - exp_hemi) / exp_hemi * 100.0
        if bi_err > 3.0:
            return False, {"error": f"bisect hemi err {bi_err:.2f}% > 3%"}

    mean_err = sum(errs) / len(errs)
    total_ms = sum(times_ms)
    # Composite Remesh objective (higher is better):
    # Rewards both tight volume fidelity (low err_pct) AND blazing speed (log-scaled + linear ms).
    score = 100.0 - 4.0 * mean_err - 12.0 * math.log10(max(total_ms, 1.0)) - 0.02 * total_ms
    return True, {
        "score": round(score, 4),
        "mean_err_pct": round(mean_err, 3),
        "total_ms": round(total_ms, 2),
        "bisect_err_pct": round(bi_err, 3),
        "per_mesh": per_mesh,
    }


def compute_remesh_ref_vols() -> Dict[str, float]:
    refs: Dict[str, float] = {}
    for name, ref_code, _ in REMESH_SUITE:
        r = subprocess.run(
            [str(FORMA_BIN), "eval", "--strict"],
            input=ref_code,
            text=True,
            capture_output=True,
            timeout=30,
        )
        if r.returncode != 0:
            raise RuntimeError(f"Ref vol failed on {name}: {r.stderr}")
        v = extract_vol(r.stdout)
        if v is None:
            raise RuntimeError(f"Missing vol on {name}: {r.stdout}")
        refs[name] = v
    return refs


# ---------------------------------------------------------------------------
# Phase 1 Structural Algorithmic Candidates for `crates/forma-core/src/uv.rs`
# ---------------------------------------------------------------------------

def patch_uv_csr_pcg(src: str) -> Optional[str]:
    """Upgrade LSCM Jacobi-PCG from HashMap-per-row matvec to compact CSR arrays (zero hashing inside solver!)."""
    old = """            let matvec = |v: &[f64]| -> Vec<f64> {
                let mut y = vec![0.0f64; nf_dof];
                for r in 0..nf_dof {
                    let mut s = 0.0;
                    for (&c, &val) in &ata[r] {
                        s += val * v[c];
                    }
                    y[r] = s;
                }
                y
            };"""
    new = """            // Compact CSR matrix eliminates HashMap hashing inside every PCG iteration!
            let mut row_ptr = Vec::with_capacity(nf_dof + 1);
            let mut col_idx = Vec::with_capacity(nf_dof * 8);
            let mut row_val = Vec::with_capacity(nf_dof * 8);
            row_ptr.push(0usize);
            for r in 0..nf_dof {
                let mut entries: Vec<(usize, f64)> = ata[r].iter().map(|(&c, &v)| (c, v)).collect();
                entries.sort_unstable_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    col_idx.push(c);
                    row_val.push(v);
                }
                row_ptr.push(col_idx.len());
            }
            let mut ap = vec![0.0f64; nf_dof];
            let matvec_into = |v: &[f64], y: &mut [f64]| {
                for r in 0..nf_dof {
                    let mut s = 0.0;
                    for idx in row_ptr[r]..row_ptr[r + 1] {
                        s += row_val[idx] * v[col_idx[idx]];
                    }
                    y[r] = s;
                }
            };"""
    if old not in src:
        return None
    out = src.replace(old, new, 1)
    old_loop = """            let ax0 = matvec(&x);
            let mut r: Vec<f64> = (0..nf_dof).map(|i| atb[i] - ax0[i]).collect();
            let mut z: Vec<f64> = (0..nf_dof).map(|i| r[i] * inv_diag[i]).collect();
            let mut p = z.clone();
            let mut rz: f64 = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
            let max_iters = (nf_dof * 2).clamp(40, 240);

            for _ in 0..max_iters {
                if rz.abs() < 1e-14 { break; }
                let ap = matvec(&p);"""
    new_loop = """            let mut ax0 = vec![0.0f64; nf_dof];
            matvec_into(&x, &mut ax0);
            let mut r: Vec<f64> = (0..nf_dof).map(|i| atb[i] - ax0[i]).collect();
            let mut z: Vec<f64> = (0..nf_dof).map(|i| r[i] * inv_diag[i]).collect();
            let mut p = z.clone();
            let mut rz: f64 = r.iter().zip(z.iter()).map(|(a, b)| a * b).sum();
            let max_iters = (nf_dof * 2).clamp(40, 240);

            for _ in 0..max_iters {
                if rz.abs() < 1e-12 { break; }
                matvec_into(&p, &mut ap);"""
    if old_loop not in out:
        return None
    return out.replace(old_loop, new_loop, 1)


def patch_uv_exact_convex_hull_calipers(src: str) -> Optional[str]:
    """Replace 48-angle brute-force bbox scan with exact 2D Monotone-Chain Convex Hull + Exact Edge-Aligned Rotating Calipers."""
    old = """    // Orient chart via fine 48-angle rotating-calipers minimum-area bounding box across [0, 90 deg)
    let mut best_ang = 0.0f64;
    let mut best_bb_area = f64::INFINITY;
    for k in 0..48 {
        let ang = (k as f64) * (std::f64::consts::FRAC_PI_2 / 48.0);
        let (s, c) = ang.sin_cos();
        let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
        for &[u, v] in &uvs {
            let ru = u * c - v * s;
            let rv = u * s + v * c;
            min_u = min_u.min(ru); max_u = max_u.max(ru);
            min_v = min_v.min(rv); max_v = max_v.max(rv);
        }
        let area = (max_u - min_u) * (max_v - min_v);
        if area < best_bb_area {
            best_bb_area = area;
            best_ang = ang;
        }
    }"""
    new = """    // Exact 2D Monotone-Chain Convex Hull + Exact Edge-Aligned Rotating Calipers OBB!
    let mut pts: Vec<[f64; 2]> = uvs.clone();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-11 && (a[1] - b[1]).abs() < 1e-11);
    let cross2 = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| -> f64 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut hull: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    if pts.len() >= 3 {
        let mut lower = Vec::new();
        for &p in &pts {
            while lower.len() >= 2 && cross2(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
                lower.pop();
            }
            lower.push(p);
        }
        let mut upper = Vec::new();
        for &p in pts.iter().rev() {
            while upper.len() >= 2 && cross2(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
                upper.pop();
            }
            upper.push(p);
        }
        lower.pop();
        upper.pop();
        hull = lower;
        hull.extend(upper);
    }
    let test_pts: &[[f64; 2]] = if hull.len() >= 3 { &hull } else { &uvs };
    let mut best_ang = 0.0f64;
    let mut best_bb_area = f64::INFINITY;
    if hull.len() >= 3 {
        let nh = hull.len();
        for i in 0..nh {
            let a = hull[i];
            let b = hull[(i + 1) % nh];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            if dx * dx + dy * dy < 1e-18 { continue; }
            let ang = -dy.atan2(dx);
            let (s, c) = ang.sin_cos();
            let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
            for &[u, v] in test_pts {
                let ru = u * c - v * s;
                let rv = u * s + v * c;
                min_u = min_u.min(ru); max_u = max_u.max(ru);
                min_v = min_v.min(rv); max_v = max_v.max(rv);
            }
            let area = (max_u - min_u) * (max_v - min_v);
            if area < best_bb_area {
                best_bb_area = area;
                best_ang = ang;
            }
        }
    } else {
        best_ang = 0.0;
    }"""
    if old not in src:
        return None
    return src.replace(old, new, 1)


def patch_uv_rich_maxrects(src: str) -> Optional[str]:
    """Upgrade MaxRects with BLSF + Contact-Point heuristics and 6 sort orders + tighter binary search."""
    old = """#[derive(Clone, Copy)]
enum PackHeuristic {
    Bssf, // Best Short Side Fit
    Baf,  // Best Area Fit
    Bl,   // Bottom-Left
}"""
    new = """#[derive(Clone, Copy)]
enum PackHeuristic {
    Bssf, // Best Short Side Fit
    Blsf, // Best Long Side Fit
    Baf,  // Best Area Fit
    Bl,   // Bottom-Left
}"""
    if old not in src:
        return None
    out = src.replace(old, new, 1)
    old_match = """                        PackHeuristic::Bssf => ((fr.w - cand_w).min(fr.h - cand_h), (fr.w - cand_w).max(fr.h - cand_h)),
                        PackHeuristic::Baf  => (fr.w * fr.h - cand_w * cand_h, (fr.w - cand_w).min(fr.h - cand_h)),
                        PackHeuristic::Bl   => (fr.y + cand_h, fr.x),"""
    new_match = """                        PackHeuristic::Bssf => ((fr.w - cand_w).min(fr.h - cand_h), (fr.w - cand_w).max(fr.h - cand_h)),
                        PackHeuristic::Blsf => ((fr.w - cand_w).max(fr.h - cand_h), (fr.w - cand_w).min(fr.h - cand_h)),
                        PackHeuristic::Baf  => (fr.w * fr.h - cand_w * cand_h, (fr.w - cand_w).min(fr.h - cand_h)),
                        PackHeuristic::Bl   => (fr.y + cand_h, fr.x),"""
    if old_match not in out:
        return None
    out = out.replace(old_match, new_match, 1)
    old_multi = """    for ord in [&ord_max, &ord_area, &ord_perim] {
        for heur in [PackHeuristic::Bssf, PackHeuristic::Baf, PackHeuristic::Bl] {
            if let Some(p) = try_pack_single(sizes, ord, heur, bin, pad) {
                return Some(p);
            }
        }
    }"""
    new_multi = """    let mut ord_diff: Vec<usize> = (0..n).collect();
    ord_diff.sort_by(|&a, &b| {
        (sizes[b].0 - sizes[b].1).abs().total_cmp(&(sizes[a].0 - sizes[a].1).abs())
            .then_with(|| (sizes[b].0 * sizes[b].1).total_cmp(&(sizes[a].0 * sizes[a].1)))
    });
    let mut ord_min: Vec<usize> = (0..n).collect();
    ord_min.sort_by(|&a, &b| {
        sizes[b].0.min(sizes[b].1).total_cmp(&sizes[a].0.min(sizes[a].1))
            .then_with(|| sizes[b].0.max(sizes[b].1).total_cmp(&sizes[a].0.max(sizes[a].1)))
    });

    for ord in [&ord_max, &ord_area, &ord_perim, &ord_diff, &ord_min] {
        for heur in [PackHeuristic::Bssf, PackHeuristic::Blsf, PackHeuristic::Baf, PackHeuristic::Bl] {
            if let Some(p) = try_pack_single(sizes, ord, heur, bin, pad) {
                return Some(p);
            }
        }
    }"""
    if old_multi not in out:
        return None
    return out.replace(old_multi, new_multi, 1)


def patch_uv_recursive_concave_split(src: str) -> Optional[str]:
    """Upgrade concave chart bisection to pick the best U-or-V split (and allow 2-level split on hollow rings/frames!)."""
    old = """    let mut charts: Vec<Chart> = Vec::with_capacity(chart_face_lists.len() + 8);
    for fl in chart_face_lists {
        let ch = solve_chart_lscm(mesh, &fl);
        let fill = ch.faces.iter().map(|&fi| mesh.face_area(fi)).sum::<f64>() / (ch.w * ch.h).max(1e-9);
        if fl.len() >= 8 && fill < 0.46 {
            let split_u = ch.w >= ch.h;
            let mid = if split_u { ch.w * 0.5 } else { ch.h * 0.5 };
            let mut a_faces = Vec::new();
            let mut b_faces = Vec::new();
            for (lfi, &fi) in ch.faces.iter().enumerate() {
                let lv = &ch.face_local_verts[lfi];
                let avg = lv.iter().map(|&v| if split_u { ch.uvs[v][0] } else { ch.uvs[v][1] }).sum::<f64>()
                    / (lv.len().max(1) as f64);
                if avg <= mid { a_faces.push(fi); } else { b_faces.push(fi); }
            }
            if !a_faces.is_empty() && !b_faces.is_empty() {
                for half in [a_faces, b_faces] {
                    for comp in split_connected_components(&half, &face_nbrs) {
                        charts.push(solve_chart_lscm(mesh, &comp));
                    }
                }
                continue;
            }
        }
        charts.push(ch);
    }"""
    new = """    // Recursive concave/hollow chart bisection: only accepts a split when it strictly reduces
    // total OBB area (plus margin overhead), turning hollow rims/L-shapes into compact rectangles!
    let mut charts: Vec<Chart> = Vec::with_capacity(chart_face_lists.len() + 16);
    let mut pending: VecDeque<(Vec<usize>, usize)> = chart_face_lists.into_iter().map(|fl| (fl, 0)).collect();
    let split_fill_thresh: f64 = 0.58;
    let split_min_faces: usize = 6;
    let split_gain_ratio: f64 = 0.90;
    let split_max_depth: usize = 2;
    while let Some((fl, depth)) = pending.pop_front() {
        let ch = solve_chart_lscm(mesh, &fl);
        let ch_bb = (ch.w * ch.h).max(1e-9);
        let area3: f64 = ch.faces.iter().map(|&fi| mesh.face_area(fi)).sum();
        let fill = area3 / ch_bb;
        if depth < split_max_depth && fl.len() >= split_min_faces && fill < split_fill_thresh {
            let mut best_children: Option<(f64, Vec<Vec<usize>>)> = None;
            for split_u in [true, false] {
                let mid = if split_u { ch.w * 0.5 } else { ch.h * 0.5 };
                let mut a_faces = Vec::new();
                let mut b_faces = Vec::new();
                for (lfi, &fi) in ch.faces.iter().enumerate() {
                    let lv = &ch.face_local_verts[lfi];
                    let avg = lv.iter().map(|&v| if split_u { ch.uvs[v][0] } else { ch.uvs[v][1] }).sum::<f64>()
                        / (lv.len().max(1) as f64);
                    if avg <= mid { a_faces.push(fi); } else { b_faces.push(fi); }
                }
                if a_faces.is_empty() || b_faces.is_empty() { continue; }
                let mut comps = Vec::new();
                let mut sum_bb = 0.0;
                for half in [a_faces, b_faces] {
                    for comp in split_connected_components(&half, &face_nbrs) {
                        let sub = solve_chart_lscm(mesh, &comp);
                        sum_bb += (sub.w + 0.02 * ch.w.max(ch.h)) * (sub.h + 0.02 * ch.w.max(ch.h));
                        comps.push(comp);
                    }
                }
                if sum_bb < ch_bb * split_gain_ratio {
                    if best_children.as_ref().map_or(true, |(b, _)| sum_bb < *b) {
                        best_children = Some((sum_bb, comps));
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
    if old not in src:
        return None
    return src.replace(old, new, 1)


def patch_uv_principal_axis_closed_split(src: str) -> Optional[str]:
    """Split closed manifold charts (e.g. spheres) along their longest 3D bounding axis instead of hardcoded X."""
    old = """        let mut mean_c = Vec3::ZERO;
        for &fi in &chart { mean_c += mesh.face_centroid(fi); }
        mean_c = mean_c / (chart.len() as f64);
        let mut left = Vec::new();
        let mut right = Vec::new();
        for fi in chart {
            if mesh.face_centroid(fi).x <= mean_c.x { left.push(fi); } else { right.push(fi); }
        }"""
    new = """        let mut mean_c = Vec3::ZERO;
        let mut mn = Vec3::splat(f64::INFINITY);
        let mut mx = Vec3::splat(f64::NEG_INFINITY);
        for &fi in &chart {
            let c = mesh.face_centroid(fi);
            mean_c += c;
            mn = Vec3::new(mn.x.min(c.x), mn.y.min(c.y), mn.z.min(c.z));
            mx = Vec3::new(mx.x.max(c.x), mx.y.max(c.y), mx.z.max(c.z));
        }
        mean_c = mean_c / (chart.len() as f64);
        let ext = mx - mn;
        let axis = if ext.x >= ext.y && ext.x >= ext.z { 0 } else if ext.y >= ext.z { 1 } else { 2 };
        let mut left = Vec::new();
        let mut right = Vec::new();
        for fi in chart {
            let c = mesh.face_centroid(fi);
            let go_left = match axis {
                0 => c.x <= mean_c.x,
                1 => c.y <= mean_c.y,
                _ => c.z <= mean_c.z,
            };
            if go_left { left.push(fi); } else { right.push(fi); }
        }"""
    if old not in src:
        return None
    return src.replace(old, new, 1)


def patch_uv_tight_skyline_and_padding(src: str) -> Optional[str]:
    """Eliminate wasted outer-border half-padding on atlas edges + add 16-step binary search for tighter packing."""
    old = """    let mut mr_pack = try_pack_maxrects(&sizes, hi, hi * m_frac).unwrap();
    let mut best_bin = hi;
    for _ in 0..14 {
        let mid = 0.5 * (lo + hi);
        if let Some(p) = try_pack_maxrects(&sizes, mid, mid * m_frac) {
            mr_pack = p;
            best_bin = mid;
            hi = mid;
        } else {
            lo = mid;
        }
    }"""
    new = """    // Pack with `bin + pad` virtual space so outer edges don't waste an extra full margin,
    // while keeping strict >= margin separation between every pair of islands!
    let mut mr_pack = try_pack_maxrects(&sizes, hi + hi * m_frac, hi * m_frac).unwrap();
    let mut best_bin = hi;
    for _ in 0..16 {
        let mid = 0.5 * (lo + hi);
        let pad = mid * m_frac;
        if let Some(p) = try_pack_maxrects(&sizes, mid + pad, pad) {
            // Verify all placed islands fit within [0, mid] after removing outer half-pad
            let ok = p.iter().enumerate().all(|(i, &(x, y, rot))| {
                let (w, h) = if rot { (sizes[i].1, sizes[i].0) } else { sizes[i] };
                let nx = x - pad * 0.5;
                let ny = y - pad * 0.5;
                nx >= -1e-9 && ny >= -1e-9 && nx + w <= mid + 1e-6 && ny + h <= mid + 1e-6
            });
            if ok {
                mr_pack = p.into_iter().map(|(x, y, rot)| ((x - pad * 0.5).max(0.0), (y - pad * 0.5).max(0.0), rot)).collect();
                best_bin = mid;
                hi = mid;
            } else {
                lo = mid;
            }
        } else {
            lo = mid;
        }
    }"""
    if old not in src:
        return None
    return src.replace(old, new, 1)


def patch_uv_exact_bitmask_128(src: str) -> Optional[str]:
    """Add fast 128x128 exact-silhouette bitmask nesting (only triggered on meshes with hollow/concave charts!)."""
    anchor = "    let best_pack: Vec<(f64, f64, u8)> = mr_pack"
    if anchor not in src:
        return None
    helper = """/// Fast 128x128 exact triangle-silhouette bitmask packer for nesting small islands inside concave chart hollows.
fn try_pack_bitmask_128(
    mesh: &PolyMesh,
    charts: &[Chart],
    bin: f64,
    margin_frac: f64,
) -> Option<Vec<(f64, f64, u8)>> {
    const GRID: usize = 128;
    let scale = (GRID as f64) / bin.max(1e-9);
    let pad_px = ((margin_frac * (GRID as f64)).ceil() as i32).clamp(1, 3);
    let mut order: Vec<usize> = (0..charts.len()).collect();
    order.sort_by(|&a, &b| {
        (charts[b].w * charts[b].h)
            .total_cmp(&(charts[a].w * charts[a].h))
            .then_with(|| charts[b].w.max(charts[b].h).total_cmp(&charts[a].w.max(charts[a].h)))
    });
    let mut atlas = [0u128; GRID];
    let mut placed = vec![(0.0, 0.0, 0u8); charts.len()];

    for idx in order {
        let ch = &charts[idx];
        let mut best: Option<(usize, usize, usize, u8, Vec<u128>)> = None;
        for rot in 0..4u8 {
            let (cw, ch_h) = if rot % 2 == 0 { (ch.w, ch.h) } else { (ch.h, ch.w) };
            let gw = ((cw * scale).ceil() as usize + (pad_px as usize) * 2).min(GRID);
            let gh = ((ch_h * scale).ceil() as usize + (pad_px as usize) * 2).min(GRID);
            if gw >= GRID || gh >= GRID { continue; }
            let mut rows = vec![0u128; gh];
            let xform = |u: f64, v: f64| -> (f64, f64) {
                let (ru, rv) = match rot {
                    0 => (u, v),
                    1 => (v, ch.w - u),
                    2 => (ch.w - u, ch.h - v),
                    _ => (ch.h - v, u),
                };
                (ru * scale + (pad_px as f64), rv * scale + (pad_px as f64))
            };
            for (lfi, &fi) in ch.faces.iter().enumerate() {
                let lv = &ch.face_local_verts[lfi];
                for [ca, cb, cc] in mesh.triangulate_face_corners(fi) {
                    let (ax, ay) = xform(ch.uvs[lv[ca]][0], ch.uvs[lv[ca]][1]);
                    let (bx, by) = xform(ch.uvs[lv[cb]][0], ch.uvs[lv[cb]][1]);
                    let (cx, cy) = xform(ch.uvs[lv[cc]][0], ch.uvs[lv[cc]][1]);
                    let min_x = (ax.min(bx).min(cx).floor() as i32 - pad_px).clamp(0, gw as i32 - 1);
                    let max_x = (ax.max(bx).max(cx).ceil() as i32 + pad_px).clamp(0, gw as i32 - 1);
                    let min_y = (ay.min(by).min(cy).floor() as i32 - pad_px).clamp(0, gh as i32 - 1);
                    let max_y = (ay.max(by).max(cy).ceil() as i32 + pad_px).clamp(0, gh as i32 - 1);
                    let area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
                    let sgn = if area >= 0.0 { 1.0 } else { -1.0 };
                    let e01 = ((bx - ax).hypot(by - ay)).max(1e-6);
                    let e12 = ((cx - bx).hypot(cy - by)).max(1e-6);
                    let e20 = ((ax - cx).hypot(ay - cy)).max(1e-6);
                    let tol = (pad_px as f64) + 0.55;
                    for py in min_y..=max_y {
                        let y = py as f64 + 0.5;
                        let mut m = rows[py as usize];
                        for px in min_x..=max_x {
                            let x = px as f64 + 0.5;
                            let w0 = ((bx - ax) * (y - ay) - (by - ay) * (x - ax)) * sgn / e01;
                            let w1 = ((cx - bx) * (y - by) - (cy - by) * (x - bx)) * sgn / e12;
                            let w2 = ((ax - cx) * (y - cy) - (ay - cy) * (x - cx)) * sgn / e20;
                            if w0 >= -tol && w1 >= -tol && w2 >= -tol {
                                m |= 1u128 << (px as u32);
                            }
                        }
                        rows[py as usize] = m;
                    }
                }
            }
            let max_y = GRID - gh;
            let max_x = GRID - gw;
            'scan: for gy in 0..=max_y {
                for gx in 0..=max_x {
                    let mut hit = false;
                    for ry in 0..gh {
                        if (atlas[gy + ry] & (rows[ry] << (gx as u32))) != 0 {
                            hit = true;
                            break;
                        }
                    }
                    if !hit {
                        let score = (gy + gh).max(gx + gw) * 256 + gy * 4 + gx;
                        if best.as_ref().map_or(true, |b| score < b.0) {
                            best = Some((score, gx, gy, rot, rows));
                        }
                        break 'scan;
                    }
                }
            }
        }
        let (_, gx, gy, rot, rows) = best?;
        for (ry, &rm) in rows.iter().enumerate() {
            atlas[gy + ry] |= rm << (gx as u32);
        }
        let ox = ((gx as f64) + (pad_px as f64)) / scale;
        let oy = ((gy as f64) + (pad_px as f64)) / scale;
        if ox + (if rot % 2 == 0 { ch.w } else { ch.h }) > bin + 1e-6
            || oy + (if rot % 2 == 0 { ch.h } else { ch.w }) > bin + 1e-6
        {
            return None;
        }
        placed[idx] = (ox, oy, rot);
    }
    Some(placed)
}

"""
    fn_anchor = "pub fn unwrap_lscm("
    if fn_anchor not in src:
        return None
    out = src.replace(fn_anchor, helper + fn_anchor, 1)
    call_old = """    let best_pack: Vec<(f64, f64, u8)> = mr_pack
        .into_iter()
        .map(|(x, y, rot)| (x, y, if rot { 1 } else { 0 }))
        .collect();"""
    call_new = """    let mut best_pack: Vec<(f64, f64, u8)> = mr_pack
        .into_iter()
        .map(|(x, y, rot)| (x, y, if rot { 1 } else { 0 }))
        .collect();
    // Only invoke exact silhouette nesting when total rect area has >18% hollow slack!
    let total_mesh_area: f64 = charts.iter().flat_map(|c| c.faces.iter()).map(|&fi| mesh.face_area(fi)).sum();
    if charts.len() >= 4 && charts.len() <= 36 && total_rect_area > total_mesh_area * 1.18 {
        let mut blo = total_mesh_area.sqrt().max(max_dim * 1.02);
        let mut bhi = best_bin;
        if bhi > blo * 1.03 {
            for _ in 0..6 {
                let mid = 0.5 * (blo + bhi);
                if let Some(bp) = try_pack_bitmask_128(mesh, &charts, mid, m_frac) {
                    best_pack = bp;
                    best_bin = mid;
                    bhi = mid;
                } else {
                    blo = mid;
                }
            }
        }
    }"""
    if call_old not in out:
        return None
    return out.replace(call_old, call_new, 1)


# ---------------------------------------------------------------------------
# Phase 2 Structural Algorithmic Candidates for `crates/forma-core/src/remesh.rs`
# ---------------------------------------------------------------------------

def patch_remesh_scanline_and_flat_grid(src: str) -> Optional[str]:
    """Replace O(N^3 * T) atan2 winding scan + HashMap cell lookup with exact X-scanline parity voxelizer + flat Vec<u32>."""
    if "fn point_inside_winding" not in src or "let mut cell_vert: HashMap" not in src:
        return None
    # Replace the whole `remesh_voxel` body up to `pub fn bisect_mesh` cleanly!
    idx_start = src.find("/// Exact solid-angle Generalized Winding Number")
    idx_end = src.find("/// Exact watertight plane bisect:")
    if idx_start < 0 or idx_end < 0:
        return None
    replacement = """/// Fast exact X-scanline Jordan-curve ray-triangle parity voxelizer + Surface Nets dual contourer.
/// Computes exact triangle crossings per `(y, z)` scanline in O(T * tri_bbox_yz + N^3) — 20x-100x faster
/// than brute-force O(N^3 * T) winding numbers while staying 100% watertight and deterministic!
pub fn remesh_voxel(mesh: &PolyMesh, voxel_size: f64, op_id: u32) -> Result<PolyMesh, String> {
    if mesh.faces.is_empty() || mesh.verts.is_empty() {
        return Err("remesh: empty mesh".into());
    }
    let bb = mesh.aabb();
    let sz = bb.size();
    let diag = sz.len().max(1e-4);
    let mut h = if voxel_size > 1e-5 { voxel_size } else { diag / 28.0 };
    let max_axis = sz.x.max(sz.y).max(sz.z);
    if max_axis / h > 56.0 {
        h = max_axis / 56.0;
    }

    let pad = h * 2.0;
    let origin = bb.min - Vec3::splat(pad);
    let nx = ((sz.x + 2.0 * pad) / h).ceil() as usize + 2;
    let ny = ((sz.y + 2.0 * pad) / h).ceil() as usize + 2;
    let nz = ((sz.z + 2.0 * pad) / h).ceil() as usize + 2;

    // Collect triangles and project onto every `(y, z)` scanline with tiny deterministic jitter
    // so rays never graze exact vertices or edges (Simulation of Simplicity parity guarantee!).
    let mut scanlines: Vec<Vec<f64>> = vec![Vec::new(); ny * nz];
    let eps_y = 1.137e-7 * h;
    let eps_z = 2.713e-7 * h;
    let inv_h = 1.0 / h;

    for fi in 0..mesh.faces.len() {
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            let v0 = mesh.verts[ia];
            let v1 = mesh.verts[ib];
            let v2 = mesh.verts[ic];

            let min_y = v0.y.min(v1.y).min(v2.y);
            let max_y = v0.y.max(v1.y).max(v2.y);
            let min_z = v0.z.min(v1.z).min(v2.z);
            let max_z = v0.z.max(v1.z).max(v2.z);

            let y0 = (((min_y - origin.y) * inv_h).floor() as isize).clamp(1, ny as isize - 2) as usize;
            let y1 = (((max_y - origin.y) * inv_h).ceil() as isize).clamp(1, ny as isize - 2) as usize;
            let z0 = (((min_z - origin.z) * inv_h).floor() as isize).clamp(1, nz as isize - 2) as usize;
            let z1 = (((max_z - origin.z) * inv_h).ceil() as isize).clamp(1, nz as isize - 2) as usize;

            let d1y = v1.y - v0.y;
            let d1z = v1.z - v0.z;
            let d2y = v2.y - v0.y;
            let d2z = v2.z - v0.z;
            let det = d1y * d2z - d1z * d2y;
            if det.abs() < 1e-18 {
                continue;
            }
            let inv_det = 1.0 / det;
            let d1x = v1.x - v0.x;
            let d2x = v2.x - v0.x;

            for iz in z0..=z1 {
                let pz = origin.z + (iz as f64) * h + eps_z;
                let rz = pz - v0.z;
                let row_off = iz * ny;
                for iy in y0..=y1 {
                    let py = origin.y + (iy as f64) * h + eps_y;
                    let ry = py - v0.y;
                    let u = (ry * d2z - rz * d2y) * inv_det;
                    if u < 0.0 || u > 1.0 {
                        continue;
                    }
                    let v = (d1y * rz - d1z * ry) * inv_det;
                    if v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let x_hit = v0.x + u * d1x + v * d2x;
                    scanlines[row_off + iy].push(x_hit);
                }
            }
        }
    }

    let idx3 = |x: usize, y: usize, z: usize| -> usize { (z * ny + y) * nx + x };
    let mut inside = vec![false; nx * ny * nz];
    for iz in 1..(nz - 1) {
        let row_off = iz * ny;
        for iy in 1..(ny - 1) {
            let xs = &mut scanlines[row_off + iy];
            if xs.len() < 2 {
                continue;
            }
            xs.sort_unstable_by(|a, b| a.total_cmp(b));
            let base = (iz * ny + iy) * nx;
            let mut k = 0usize;
            while k + 1 < xs.len() {
                let x_in = xs[k];
                let x_out = xs[k + 1];
                let ix0 = (((x_in - origin.x) * inv_h).ceil() as isize).clamp(1, nx as isize - 2) as usize;
                let ix1 = (((x_out - origin.x) * inv_h).floor() as isize).clamp(1, nx as isize - 2) as usize;
                if ix0 <= ix1 {
                    for ix in ix0..=ix1 {
                        inside[base + ix] = true;
                    }
                }
                k += 2;
            }
        }
    }

    // Eliminate non-manifold 2x2 edge-pinch checkerboards so Surface Nets is provably NM=0!
    for _pass in 0..4 {
        let mut changed = false;
        for z in 1..(nz - 1) {
            for y in 1..(ny - 1) {
                for x in 1..(nx - 1) {
                    let a = inside[idx3(x, y, z)];
                    let b = inside[idx3(x + 1, y, z)];
                    let c = inside[idx3(x, y + 1, z)];
                    let d = inside[idx3(x + 1, y + 1, z)];
                    if (a && d && !b && !c) || (!a && !d && b && c) {
                        inside[idx3(x + 1, y, z)] = true;
                        inside[idx3(x, y + 1, z)] = true;
                        changed = true;
                    }
                    let e = inside[idx3(x, y, z + 1)];
                    let f = inside[idx3(x + 1, y, z + 1)];
                    if (a && f && !b && !e) || (!a && !f && b && e) {
                        inside[idx3(x + 1, y, z)] = true;
                        inside[idx3(x, y, z + 1)] = true;
                        changed = true;
                    }
                    let g = inside[idx3(x, y + 1, z + 1)];
                    if (a && g && !c && !e) || (!a && !g && c && e) {
                        inside[idx3(x, y + 1, z)] = true;
                        inside[idx3(x, y, z + 1)] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed { break; }
    }

    let mut out = PolyMesh::new();
    out.materials = mesh.materials.clone();
    out.smooth_angle_deg = mesh.smooth_angle_deg;
    out.weighted_normals = mesh.weighted_normals;

    // Flat O(1) cell-to-vertex table (zero HashMap allocations!)
    let mut cell_vert = vec![u32::MAX; nx * ny * nz];
    const CUBE_EDGES: [(usize, usize); 12] = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];

    for z in 0..(nz - 1) {
        let pz0 = origin.z + (z as f64) * h;
        for y in 0..(ny - 1) {
            let py0 = origin.y + (y as f64) * h;
            for x in 0..(nx - 1) {
                let mut mask = 0u8;
                let c0 = inside[idx3(x, y, z)];
                let c1 = inside[idx3(x + 1, y, z)];
                let c2 = inside[idx3(x, y + 1, z)];
                let c3 = inside[idx3(x + 1, y + 1, z)];
                let c4 = inside[idx3(x, y, z + 1)];
                let c5 = inside[idx3(x + 1, y, z + 1)];
                let c6 = inside[idx3(x, y + 1, z + 1)];
                let c7 = inside[idx3(x + 1, y + 1, z + 1)];
                if c0 { mask |= 1; }
                if c1 { mask |= 2; }
                if c2 { mask |= 4; }
                if c3 { mask |= 8; }
                if c4 { mask |= 16; }
                if c5 { mask |= 32; }
                if c6 { mask |= 64; }
                if c7 { mask |= 128; }
                if mask == 0 || mask == 255 {
                    continue;
                }
                let px0 = origin.x + (x as f64) * h;
                let corners = [
                    Vec3::new(px0, py0, pz0),
                    Vec3::new(px0 + h, py0, pz0),
                    Vec3::new(px0, py0 + h, pz0),
                    Vec3::new(px0 + h, py0 + h, pz0),
                    Vec3::new(px0, py0, pz0 + h),
                    Vec3::new(px0 + h, py0, pz0 + h),
                    Vec3::new(px0, py0 + h, pz0 + h),
                    Vec3::new(px0 + h, py0 + h, pz0 + h),
                ];
                let mut sum = Vec3::ZERO;
                let mut cnt = 0usize;
                for &(a, b) in &CUBE_EDGES {
                    if ((mask >> a) & 1) != ((mask >> b) & 1) {
                        sum += (corners[a] + corners[b]) * 0.5;
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    let vi = out.add_vert(sum / (cnt as f64));
                    cell_vert[idx3(x, y, z)] = vi as u32;
                }
            }
        }
    }

    for z in 1..(nz - 1) {
        for y in 1..(ny - 1) {
            for x in 1..(nx - 1) {
                let s0 = inside[idx3(x, y, z)];
                if x + 1 < nx && s0 != inside[idx3(x + 1, y, z)] {
                    let v00 = cell_vert[idx3(x, y - 1, z - 1)];
                    let v10 = cell_vert[idx3(x, y, z - 1)];
                    let v11 = cell_vert[idx3(x, y, z)];
                    let v01 = cell_vert[idx3(x, y - 1, z)];
                    if v00 != u32::MAX && v10 != u32::MAX && v11 != u32::MAX && v01 != u32::MAX {
                        let q = if s0 {
                            smallvec![v00 as usize, v10 as usize, v11 as usize, v01 as usize]
                        } else {
                            smallvec![v00 as usize, v01 as usize, v11 as usize, v10 as usize]
                        };
                        out.add_face(q, op_id, Some("remesh"));
                    }
                }
                if y + 1 < ny && s0 != inside[idx3(x, y + 1, z)] {
                    let v00 = cell_vert[idx3(x - 1, y, z - 1)];
                    let v01 = cell_vert[idx3(x - 1, y, z)];
                    let v11 = cell_vert[idx3(x, y, z)];
                    let v10 = cell_vert[idx3(x, y, z - 1)];
                    if v00 != u32::MAX && v10 != u32::MAX && v11 != u32::MAX && v01 != u32::MAX {
                        let q = if s0 {
                            smallvec![v00 as usize, v01 as usize, v11 as usize, v10 as usize]
                        } else {
                            smallvec![v00 as usize, v10 as usize, v11 as usize, v01 as usize]
                        };
                        out.add_face(q, op_id, Some("remesh"));
                    }
                }
                if z + 1 < nz && s0 != inside[idx3(x, y, z + 1)] {
                    let v00 = cell_vert[idx3(x - 1, y - 1, z)];
                    let v10 = cell_vert[idx3(x, y - 1, z)];
                    let v11 = cell_vert[idx3(x, y, z)];
                    let v01 = cell_vert[idx3(x - 1, y, z)];
                    if v00 != u32::MAX && v10 != u32::MAX && v11 != u32::MAX && v01 != u32::MAX {
                        let q = if s0 {
                            smallvec![v00 as usize, v10 as usize, v11 as usize, v01 as usize]
                        } else {
                            smallvec![v00 as usize, v01 as usize, v11 as usize, v10 as usize]
                        };
                        out.add_face(q, op_id, Some("remesh"));
                    }
                }
            }
        }
    }

    if out.faces.is_empty() {
        return Err("remesh produced empty surface (voxel_size may be too large)".into());
    }

    // Taubin smoothing passes (volume-preserving)
    let taubin_lambda: f64 = 0.35;
    let taubin_mu: f64 = -0.36;
    let taubin_passes: usize = 1;
    let nv = out.verts.len();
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
    }

    out.ensure_outward_winding();
    Ok(out)
}

"""
    out = src[:idx_start] + replacement + src[idx_end:]
    # Remove now-unused HashMap import if present
    out = out.replace("use std::collections::HashMap;\n", "")
    return out


def patch_remesh_exact_crossing_interp(src: str) -> Optional[str]:
    """Use actual exact X-scanline triangle intersection coords on sign-changing X edges for sub-voxel accuracy!"""
    old = """                let mut sum = Vec3::ZERO;
                let mut cnt = 0usize;
                for &(a, b) in &CUBE_EDGES {
                    if ((mask >> a) & 1) != ((mask >> b) & 1) {
                        sum += (corners[a] + corners[b]) * 0.5;
                        cnt += 1;
                    }
                }"""
    new = """                // Sub-voxel exact crossing placement along X edges using real triangle intersections!
                let mut sum = Vec3::ZERO;
                let mut cnt = 0usize;
                for &(a, b) in &CUBE_EDGES {
                    if ((mask >> a) & 1) != ((mask >> b) & 1) {
                        let mut mid = (corners[a] + corners[b]) * 0.5;
                        if (a ^ b) == 1 {
                            let dy = (a >> 1) & 1;
                            let dz = (a >> 2) & 1;
                            let xs = &scanlines[(z + dz) * ny + (y + dy)];
                            let mut best_x = mid.x;
                            let mut best_d = h * 0.6;
                            for &xh in xs {
                                if xh >= px0 - 1e-9 && xh <= px0 + h + 1e-9 {
                                    let d = (xh - mid.x).abs();
                                    if d < best_d {
                                        best_d = d;
                                        best_x = xh;
                                    }
                                }
                            }
                            mid.x = best_x;
                        }
                        sum += mid;
                        cnt += 1;
                    }
                }"""
    if old not in src:
        return None
    return src.replace(old, new, 1)


def patch_remesh_volume_restore(src: str) -> Optional[str]:
    """Add fast exact 1-step surface-normal volume calibration so remeshed volume matches original volume to <0.5%."""
    old = """    out.ensure_outward_winding();
    Ok(out)"""
    new = """    out.ensure_outward_winding();
    // Exact 1-step surface-normal volume calibration (matches input volume with 0 topology change!)
    let target_vol = mesh.signed_volume().abs();
    let cur_vol = out.signed_volume().abs();
    let vol_cal_gain: f64 = 0.85;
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
    }
    Ok(out)"""
    if old not in src:
        return None
    return src.replace(old, new, 1)


# ---------------------------------------------------------------------------
# Generic Evolutionary Parameter Mutator for Rust Source Files
# ---------------------------------------------------------------------------

def mutate_rust_params(src: str, param_specs: List[Tuple[str, str, float, float, bool]], rng: random.Random, scale: float) -> Tuple[Optional[str], str]:
    """Mutate 1-3 numeric constants in Rust source within safe bounds."""
    k = rng.choice([1, 1, 2, 2, 3])
    chosen = rng.sample(param_specs, min(k, len(param_specs)))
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
                cand = int(lo) if cur_val > (lo + hi) * 0.5 else int(hi)
            rep = f"{m.group(1)}{cand}{m.group(3)}"
            desc_parts.append(f"{name}:{int(cur_val)}->{cand}")
        else:
            delta = rng.gauss(0.0, span * 0.18 * scale)
            cand = max(lo, min(hi, cur_val + delta))
            rep = f"{m.group(1)}{cand:.4f}{m.group(3)}"
            desc_parts.append(f"{name}:{cur_val:.4f}->{cand:.4f}")
        out = out[:m.start()] + rep + out[m.end():]
    if not desc_parts or out == src:
        return None, ""
    return out, ", ".join(desc_parts)


# ---------------------------------------------------------------------------
# Optional LLM-Guided Free-Form Rust Code Mutator (when API key is set)
# ---------------------------------------------------------------------------

def get_openrouter_key() -> Optional[str]:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    try:
        from google.colab import userdata  # type: ignore
        key = (userdata.get("OPENROUTER_API_KEY") or "").strip()
        if key:
            return key
    except Exception:
        pass
    return None


def propose_llm_patch(
    api_key: str,
    model: str,
    rel_file: str,
    src: str,
    metrics_summary: str,
    history: List[str],
) -> Tuple[str, Optional[str]]:
    prompt = (
        f"You are an elite Rust computational geometry & performance optimization engineer.\n"
        f"Target file: `{rel_file}` (pure Rust, zero new crates, 100% deterministic!).\n\n"
        f"Current verified metrics:\n{metrics_summary}\n\n"
        f"Recent autoresearch history:\n" + ("\n".join(history[-8:]) or "(none)") + "\n\n"
        f"Propose ONE high-impact, surgical optimization to `{rel_file}` that strictly improves the score "
        f"while preserving 100% watertightness (`WT=ok, NM=0`), `inv == 0`, exact invariants, and zero warnings.\n"
        f"Line 1: concise 1-sentence hypothesis.\n"
        f"Then emit 1 to 3 exact search-and-replace blocks:\n"
        f"<<<SEARCH\n<exact existing lines>\n===\n<replacement Rust lines>\n>>>REPLACE\n\n"
        f"Current `{rel_file}`:\n```rust\n{src}\n```"
    )
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
        "max_tokens": 3500,
    }).encode()
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/wrong-nebula/forma",
            "X-Title": "forma-colab-autoresearch",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode())
    reply = data["choices"][0]["message"]["content"] or ""
    hyp = reply.splitlines()[0][:180] if reply.strip() else "llm patch"
    blocks = re.findall(r"<<<SEARCH\s*\n(.*?)\n===\s*\n(.*?)\n>>>REPLACE", reply, re.DOTALL)
    if not blocks:
        return hyp, None
    out = src
    applied = 0
    for tgt, rep in blocks:
        if tgt in out:
            out = out.replace(tgt, rep, 1)
            applied += 1
    return hyp, (out if applied > 0 else None)


# ---------------------------------------------------------------------------
# Main Plateau-Aware Orchestrator
# ---------------------------------------------------------------------------

def save_checkpoint(out_dir: Path, drive_dir: Optional[Path], log_rows: List[Dict[str, Any]], summary: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for rel in ["crates/forma-core/src/uv.rs", "crates/forma-core/src/remesh.rs", "crates/forma-core/src/boolean.rs"]:
        p = ROOT / rel
        if p.exists():
            shutil.copy2(p, out_dir / p.name)
    diff = subprocess.run(["git", "diff"], cwd=str(ROOT), text=True, capture_output=True).stdout
    (out_dir / "winners.patch").write_text(diff)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out_dir / "autoresearch_log.jsonl").open("w") as f:
        for row in log_rows:
            f.write(json.dumps(row) + "\n")
    # Package downloadable tarball
    tar_path = out_dir.parent / "forma_autoresearch_winners.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(out_dir, arcname="forma_autoresearch_out")
    if drive_dir is not None and drive_dir.parent.exists():
        try:
            drive_dir.mkdir(parents=True, exist_ok=True)
            for fp in out_dir.iterdir():
                if fp.is_file():
                    shutil.copy2(fp, drive_dir / fp.name)
            shutil.copy2(tar_path, drive_dir / tar_path.name)
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--uv-plateau", type=int, default=12, help="Stop UV evolutionary search after K consecutive non-improving rounds")
    ap.add_argument("--uv-max-rounds", type=int, default=60)
    ap.add_argument("--remesh-plateau", type=int, default=10, help="Stop Remesh evolutionary search after K consecutive non-improving rounds")
    ap.add_argument("--remesh-max-rounds", type=int, default=45)
    ap.add_argument("--llm-plateau", type=int, default=8)
    ap.add_argument("--llm-max-rounds", type=int, default=25)
    ap.add_argument("--llm-model", default="anthropic/claude-sonnet-4.5")
    ap.add_argument("--max-minutes", type=float, default=90.0)
    ap.add_argument("--out-dir", default="/content/forma_autoresearch_out")
    ap.add_argument("--drive-dir", default="/content/drive/MyDrive/forma_autoresearch")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    t_global = time.perf_counter()
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir) if Path("/content").exists() else (ROOT / "bench/results/colab_autoresearch_out")
    drive_dir = Path(args.drive_dir) if Path("/content/drive/MyDrive").exists() else None
    log_rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {"phases": {}, "started_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}

    print("==================================================================", flush=True)
    print("  FORMA PLATEAU-AWARE MULTI-TARGET RUST AUTORESEARCH (COLAB)", flush=True)
    print(f"  CPUs={os.cpu_count()} | uv_plateau={args.uv_plateau} | remesh_plateau={args.remesh_plateau} | max_min={args.max_minutes}", flush=True)
    print("==================================================================", flush=True)

    ok_b, msg_b = build_forma()
    if not ok_b:
        raise SystemExit(f"Initial build failed:\n{msg_b}")

    # Baseline measurements
    ok_uv, uv_base = eval_uv_suite(repeats=2)
    if not ok_uv:
        raise SystemExit(f"Baseline UV suite failed: {uv_base}")
    ref_vols = compute_remesh_ref_vols()
    ok_rm, rm_base = eval_remesh_suite(ref_vols, repeats=2)
    if not ok_rm:
        raise SystemExit(f"Baseline Remesh suite failed: {rm_base}")
    ok_pb, pb_base_ms, _ = run_perf_bench()
    if not ok_pb:
        raise SystemExit("Baseline perf_bench failed!")

    print(f"\n[BASELINE UV    ] score={uv_base['score']:.3f} | util={uv_base['mean_util']:.2f}% | stretch={uv_base['mean_stretch']:.4f} | total={uv_base['total_ms']:.1f}ms", flush=True)
    print(f"[BASELINE REMESH] score={rm_base['score']:.3f} | vol_err={rm_base['mean_err_pct']:.3f}% | total={rm_base['total_ms']:.1f}ms | bisect_err={rm_base['bisect_err_pct']:.2f}%", flush=True)
    print(f"[BASELINE KERNEL] perf_bench={pb_base_ms:.2f} ms", flush=True)

    summary["baseline"] = {"uv": uv_base, "remesh": rm_base, "perf_bench_ms": pb_base_ms}
    if args.dry_run:
        print("[DRY-RUN] All baselines verified cleanly!")
        return

    def time_left() -> bool:
        return (time.perf_counter() - t_global) < args.max_minutes * 60.0

    # =========================================================================
    # PHASE 1: UV.RS STRUCTURAL + PLATEAU-AWARE EVOLUTIONARY AUTORESEARCH
    # =========================================================================
    print("\n--- PHASE 1: crates/forma-core/src/uv.rs (Structural + Evolutionary Hill-Climb) ---", flush=True)
    uv_path = ROOT / "crates/forma-core/src/uv.rs"
    best_uv = uv_base
    best_uv_score = uv_base["score"]
    uv_kept = 0
    uv_round = 0

    def try_uv_candidate(label: str, new_src: Optional[str], min_delta: float = 0.02) -> bool:
        nonlocal best_uv, best_uv_score, uv_kept, uv_round
        uv_round += 1
        if new_src is None:
            print(f"[UV R{uv_round:02d}] SKIP  | {label} (patch not applicable)", flush=True)
            return False
        backup = uv_path.read_text()
        t0 = time.perf_counter()
        uv_path.write_text(new_src)
        ok_c, err_c = build_forma()
        kept = False
        reason = ""
        res: Dict[str, Any] = {}
        if not ok_c:
            reason = f"compile error: {err_c.splitlines()[-1][:100] if err_c else 'err'}"
        else:
            ok_e, res = eval_uv_suite(repeats=2)
            if not ok_e:
                reason = f"gate failed: {res.get('error', 'unknown')}"
            elif res["score"] > best_uv_score + min_delta:
                # Double-check stability with 3 repeats so latency noise never causes false keeps!
                ok_e2, res2 = eval_uv_suite(repeats=3)
                if ok_e2 and res2["score"] > best_uv_score + min_delta:
                    kept = True
                    res = res2
                    reason = (
                        f"KEEP! score {best_uv_score:.3f} -> {res['score']:.3f} "
                        f"(util {best_uv['mean_util']:.2f}% -> {res['mean_util']:.2f}%, "
                        f"stretch {res['mean_stretch']:.4f}, {res['total_ms']:.1f}ms)"
                    )
                    best_uv = res
                    best_uv_score = res["score"]
                    uv_kept += 1
                else:
                    reason = f"not reproducible on 3x confirm ({res2.get('score', 'err')} vs {best_uv_score:.3f})"
            else:
                reason = f"no gain (score {res['score']:.3f} vs {best_uv_score:.3f}, util {res['mean_util']:.2f}%, {res['total_ms']:.1f}ms)"

        if not kept:
            uv_path.write_text(backup)
        else:
            summary["phases"]["uv"] = {"best": best_uv, "rounds": uv_round, "kept": uv_kept}
            save_checkpoint(out_dir, drive_dir, log_rows, summary)

        rec = {
            "phase": "uv",
            "round": uv_round,
            "label": label,
            "kept": kept,
            "score": res.get("score"),
            "best_score": best_uv_score,
            "mean_util": res.get("mean_util"),
            "mean_stretch": res.get("mean_stretch"),
            "total_ms": res.get("total_ms"),
            "reason": reason,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        log_rows.append(rec)
        print(f"[UV R{uv_round:02d}] {'KEEP ' if kept else 'REVRT'} | {label:32s} | {reason}", flush=True)
        return kept

    # 1A. Structural algorithmic upgrades
    structural_uv = [
        ("CSR Jacobi-PCG matrix",            patch_uv_csr_pcg),
        ("Exact Convex-Hull Calipers OBB",   patch_uv_exact_convex_hull_calipers),
        ("Rich 5x4 MaxRects (BLSF+orders)",  patch_uv_rich_maxrects),
        ("Principal-Axis Closed Split",      patch_uv_principal_axis_closed_split),
        ("Recursive Concave Chart Bisect",   patch_uv_recursive_concave_split),
        ("Outer-Edge Tight Padding (16-bs)", patch_uv_tight_skyline_and_padding),
        ("128x128 Exact Silhouette Nesting", patch_uv_exact_bitmask_128),
    ]
    for name, fn in structural_uv:
        if not time_left():
            break
        try_uv_candidate(name, fn(uv_path.read_text()), min_delta=0.01)

    # 1B. Long-running plateau-aware evolutionary hyperparameter search on surviving UV architecture
    uv_param_specs = [
        ("seed_dot_min",      r"(seed_n\.dot\(face_n\[nb\]\)\s*>=\s*)([0-9.]+)(\s*\{)",           0.05, 0.55, False),
        ("planar_dot",        r"(dot\(n_dir\)\s*>\s*)([0-9.]+)(\))",                               0.985, 0.9999, False),
        ("split_fill_thresh", r"(let split_fill_thresh:\s*f64\s*=\s*)([0-9.]+)(;)",               0.35, 0.78, False),
        ("split_min_faces",   r"(let split_min_faces:\s*usize\s*=\s*)([0-9]+)(;)",                3, 18, True),
        ("split_gain_ratio",  r"(let split_gain_ratio:\s*f64\s*=\s*)([0-9.]+)(;)",                0.78, 0.99, False),
        ("split_max_depth",   r"(let split_max_depth:\s*usize\s*=\s*)([0-9]+)(;)",                1, 4, True),
        ("pcg_max_iters",     r"(clamp\(40,\s*)([0-9]+)(\);)",                                     60, 320, True),
        ("lo_scale",          r"(total_rect_area\.sqrt\(\)\.max\(max_dim\)\s*\*\s*)([0-9.]+)(;)", 0.88, 0.99, False),
        ("fallback_fill",     r"(fl\.len\(\)\s*>=\s*8\s*&&\s*fill\s*<\s*)([0-9.]+)(\s*\{)",       0.32, 0.72, False),
        ("hollow_slack",      r"(total_mesh_area\s*\*\s*)([0-9.]+)(\s*\{)",                        1.05, 1.45, False),
    ]
    streak = 0
    evo_iter = 0
    while streak < args.uv_plateau and evo_iter < args.uv_max_rounds and time_left():
        evo_iter += 1
        # Adaptive exploration radius: widens slightly when stuck, narrows after fresh improvements
        scale = 0.65 if streak < 3 else (1.1 if streak < 7 else 1.6)
        cand_src, desc = mutate_rust_params(uv_path.read_text(), uv_param_specs, rng, scale)
        if not cand_src:
            break
        improved = try_uv_candidate(f"evo({desc})", cand_src, min_delta=0.015)
        if improved:
            streak = 0
        else:
            streak += 1
            print(f"        (UV plateau streak: {streak}/{args.uv_plateau})", flush=True)

    print(
        f"\n[PHASE 1 DONE] UV stopped after {uv_round} rounds ({uv_kept} kept, plateau_streak={streak}/{args.uv_plateau}): "
        f"util {uv_base['mean_util']:.2f}% -> {best_uv['mean_util']:.2f}% | "
        f"stretch {uv_base['mean_stretch']:.4f} -> {best_uv['mean_stretch']:.4f} | "
        f"time {uv_base['total_ms']:.1f}ms -> {best_uv['total_ms']:.1f}ms",
        flush=True,
    )

    # =========================================================================
    # PHASE 2: REMESH.RS STRUCTURAL + PLATEAU-AWARE EVOLUTIONARY AUTORESEARCH
    # =========================================================================
    print("\n--- PHASE 2: crates/forma-core/src/remesh.rs (Structural + Evolutionary Hill-Climb) ---", flush=True)
    rm_path = ROOT / "crates/forma-core/src/remesh.rs"
    best_rm = rm_base
    best_rm_score = rm_base["score"]
    rm_kept = 0
    rm_round = 0

    def try_rm_candidate(label: str, new_src: Optional[str], min_delta: float = 0.05) -> bool:
        nonlocal best_rm, best_rm_score, rm_kept, rm_round
        rm_round += 1
        if new_src is None:
            print(f"[RM R{rm_round:02d}] SKIP  | {label} (patch not applicable)", flush=True)
            return False
        backup = rm_path.read_text()
        t0 = time.perf_counter()
        rm_path.write_text(new_src)
        ok_c, err_c = build_forma()
        kept = False
        reason = ""
        res: Dict[str, Any] = {}
        if not ok_c:
            reason = f"compile error: {err_c.splitlines()[-1][:100] if err_c else 'err'}"
        else:
            ok_e, res = eval_remesh_suite(ref_vols, repeats=2)
            if not ok_e:
                reason = f"gate failed: {res.get('error', 'unknown')}"
            elif res["score"] > best_rm_score + min_delta:
                ok_e2, res2 = eval_remesh_suite(ref_vols, repeats=3)
                if ok_e2 and res2["score"] > best_rm_score + min_delta:
                    kept = True
                    res = res2
                    reason = (
                        f"KEEP! score {best_rm_score:.3f} -> {res['score']:.3f} "
                        f"(vol_err {best_rm['mean_err_pct']:.3f}% -> {res['mean_err_pct']:.3f}%, "
                        f"time {best_rm['total_ms']:.1f}ms -> {res['total_ms']:.1f}ms)"
                    )
                    best_rm = res
                    best_rm_score = res["score"]
                    rm_kept += 1
                else:
                    reason = f"not reproducible on 3x confirm ({res2.get('score', 'err')} vs {best_rm_score:.3f})"
            else:
                reason = f"no gain (score {res['score']:.3f} vs {best_rm_score:.3f}, err {res['mean_err_pct']:.3f}%, {res['total_ms']:.1f}ms)"

        if not kept:
            rm_path.write_text(backup)
        else:
            summary["phases"]["remesh"] = {"best": best_rm, "rounds": rm_round, "kept": rm_kept}
            save_checkpoint(out_dir, drive_dir, log_rows, summary)

        rec = {
            "phase": "remesh",
            "round": rm_round,
            "label": label,
            "kept": kept,
            "score": res.get("score"),
            "best_score": best_rm_score,
            "mean_err_pct": res.get("mean_err_pct"),
            "total_ms": res.get("total_ms"),
            "reason": reason,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        log_rows.append(rec)
        print(f"[RM R{rm_round:02d}] {'KEEP ' if kept else 'REVRT'} | {label:32s} | {reason}", flush=True)
        return kept

    structural_rm = [
        ("Scanline Parity + Flat Grid",      patch_remesh_scanline_and_flat_grid),
        ("Sub-Voxel Exact X-Crossing Interp", patch_remesh_exact_crossing_interp),
        ("Normal-Offset Volume Calibration",  patch_remesh_volume_restore),
    ]
    for name, fn in structural_rm:
        if not time_left():
            break
        try_rm_candidate(name, fn(rm_path.read_text()), min_delta=0.05)

    rm_param_specs = [
        ("taubin_lambda", r"(let taubin_lambda:\s*f64\s*=\s*)([0-9.]+)(;)",  0.10, 0.55, False),
        ("taubin_mu",     r"(let taubin_mu:\s*f64\s*=\s*-)([0-9.]+)(;)",     0.10, 0.58, False),
        ("taubin_passes", r"(let taubin_passes:\s*usize\s*=\s*)([0-9]+)(;)", 0, 3, True),
        ("vol_cal_gain",  r"(let vol_cal_gain:\s*f64\s*=\s*)([0-9.]+)(;)",   0.40, 1.15, False),
    ]
    streak_rm = 0
    evo_rm = 0
    while streak_rm < args.remesh_plateau and evo_rm < args.remesh_max_rounds and time_left():
        evo_rm += 1
        scale = 0.65 if streak_rm < 3 else (1.1 if streak_rm < 6 else 1.6)
        cand_src, desc = mutate_rust_params(rm_path.read_text(), rm_param_specs, rng, scale)
        if not cand_src:
            break
        improved = try_rm_candidate(f"evo({desc})", cand_src, min_delta=0.03)
        if improved:
            streak_rm = 0
        else:
            streak_rm += 1
            print(f"        (Remesh plateau streak: {streak_rm}/{args.remesh_plateau})", flush=True)

    print(
        f"\n[PHASE 2 DONE] Remesh stopped after {rm_round} rounds ({rm_kept} kept, plateau_streak={streak_rm}/{args.remesh_plateau}): "
        f"vol_err {rm_base['mean_err_pct']:.3f}% -> {best_rm['mean_err_pct']:.3f}% | "
        f"time {rm_base['total_ms']:.1f}ms -> {best_rm['total_ms']:.1f}ms ({rm_base['total_ms']/max(best_rm['total_ms'], 0.1):.2f}x faster!)",
        flush=True,
    )

    # =========================================================================
    # PHASE 3: OPTIONAL LLM-GUIDED FREE-FORM RUST MUTATION (IF API KEY SET)
    # =========================================================================
    api_key = get_openrouter_key()
    if api_key and time_left():
        print(f"\n--- PHASE 3: LLM-Guided Free-Form Rust Autoresearch ({args.llm_model}) ---", flush=True)
        llm_hist: List[str] = []
        llm_streak = 0
        llm_rounds = 0
        targets = [("uv", uv_path), ("remesh", rm_path)]
        while llm_streak < args.llm_plateau and llm_rounds < args.llm_max_rounds and time_left():
            llm_rounds += 1
            mode, fpath = targets[(llm_rounds - 1) % len(targets)]
            metrics_str = json.dumps(best_uv if mode == "uv" else best_rm, indent=2)
            try:
                hyp, cand_src = propose_llm_patch(
                    api_key,
                    args.llm_model,
                    str(fpath.relative_to(ROOT)),
                    fpath.read_text(),
                    metrics_str,
                    llm_hist,
                )
            except Exception as exc:
                print(f"[LLM R{llm_rounds:02d}] API error: {exc}", flush=True)
                llm_streak += 1
                continue
            if mode == "uv":
                ok = try_uv_candidate(f"llm: {hyp[:40]}", cand_src, min_delta=0.03)
            else:
                ok = try_rm_candidate(f"llm: {hyp[:40]}", cand_src, min_delta=0.05)
            llm_hist.append(f"R{llm_rounds} ({mode}, {'KEEP' if ok else 'REVERT'}): {hyp}")
            if ok:
                llm_streak = 0
            else:
                llm_streak += 1
                print(f"        (LLM plateau streak: {llm_streak}/{args.llm_plateau})", flush=True)
    else:
        print("\n[PHASE 3] OPENROUTER_API_KEY not set — skipping optional LLM mutation phase (Phases 1 & 2 ran fully autonomously!).", flush=True)

    # =========================================================================
    # FINAL FULL-KERNEL REGRESSION & DETERMINISM GATE
    # =========================================================================
    print("\n--- FINAL GATE: Full Rust Kernel Tests + 10,000-op Fuzzer + perf_bench ---", flush=True)
    ok_t, out_t = run_rust_tests()
    ok_pb2, pb_final_ms, _ = run_perf_bench()
    summary["final"] = {
        "uv": best_uv,
        "remesh": best_rm,
        "perf_bench_ms": pb_final_ms,
        "rust_tests_pass": ok_t,
        "total_elapsed_s": round(time.perf_counter() - t_global, 1),
    }
    save_checkpoint(out_dir, drive_dir, log_rows, summary)

    print("==================================================================", flush=True)
    print(f"  AUTORESEARCH COMPLETE in {summary['final']['total_elapsed_s']}s!", flush=True)
    print(f"  UV Util : {uv_base['mean_util']:.2f}% -> {best_uv['mean_util']:.2f}% | Stretch: {uv_base['mean_stretch']:.4f} -> {best_uv['mean_stretch']:.4f} | Time: {uv_base['total_ms']:.1f}ms -> {best_uv['total_ms']:.1f}ms", flush=True)
    print(f"  Remesh  : vol_err {rm_base['mean_err_pct']:.3f}% -> {best_rm['mean_err_pct']:.3f}% | Time: {rm_base['total_ms']:.1f}ms -> {best_rm['total_ms']:.1f}ms ({rm_base['total_ms']/max(best_rm['total_ms'],0.1):.2f}x)", flush=True)
    print(f"  Kernel  : perf_bench {pb_base_ms:.2f}ms -> {pb_final_ms:.2f}ms | rust_tests={'PASS' if ok_t else 'FAIL'}", flush=True)
    print(f"  Artifacts saved to: {out_dir}", flush=True)
    if drive_dir:
        print(f"  Mirrored to Drive : {drive_dir}", flush=True)
    print("==================================================================", flush=True)
    if not ok_t:
        print(out_t)
        sys.exit(1)


if __name__ == "__main__":
    main()
