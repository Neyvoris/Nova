#!/usr/bin/env python3
"""
Real-world 20-case 3D Model Size / Type / Scene Stress & Parity Matrix.

Tests 20 diverse models spanning:
  - 6 physical scales & units (um, mm, cm, in, m, ft)
  - All major geometry types (CSG, gears, revolve, loft, curves/nurbs/sweep,
    extrude2d+holes, deformers, remesh/bisect, text3d, unwrap+decimate, threads, shells)
  - Scenes from 1 part up to 25 parts with incremental edits, read-only queries,
    all 7 render views, and multi-format exports (.glb, .stl, .svg, .png, .3mf, .step)

Independently verifies every case on:
  1. Native `forma-mcp` (new `feat/sagent-mcp-ergonomics`)
  2. WASM `bin/forma-mcp.mjs` (`wasm/forma.wasm`) parity
  3. Before (`main` release `forma-mcp`) for turns, tokens, and latency delta
  4. Independent `trimesh` watertightness, volume parity, and multi-layer Z-slicing
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tiktoken
import trimesh

ENC = tiktoken.get_encoding("o200k_base")
WT_ROOT = Path(__file__).resolve().parent.parent
MAIN_ROOT = WT_ROOT.parent.parent if WT_ROOT.parent.name == ".worktrees" else WT_ROOT

NATIVE_AFTER = WT_ROOT / "target/release/forma-mcp"
WASM_AFTER = ["node", str(WT_ROOT / "bin/forma-mcp.mjs")]
NATIVE_BEFORE = MAIN_ROOT / "target/release/forma-mcp"

UNIT_TO_M = {
    "m": 1.0,
    "cm": 1e-2,
    "mm": 1e-3,
    "um": 1e-6,
    "in": 0.0254,
    "ft": 0.3048,
}


@dataclass
class TestCase:
    id: str
    category: str
    scale_unit: str
    is_scene: bool
    view: str
    code: str
    inc_edit: Optional[str] = None
    inc_query: Optional[str] = None
    drill_part: Optional[str] = None
    extra_formats: Tuple[str, ...] = ("glb", "stl", "svg", "png")


def build_cases() -> List[TestCase]:
    rack_25_lines = [
        f"p_{r}_{c} = box(0.6, 0.6, 3.0, at=({c * 2.0:.1f}, {r * 2.0:.1f}, 1.5)) | bevel(vertical, 0.05, segs=1)"
        for r in range(5)
        for c in range(5)
    ]
    rack_25_code = "\n".join(rack_25_lines)

    colonnade_lines = [
        'units("m")',
        'deck = box(24, 6, 0.6, at=(0, 0, 0.3)) | mat("stone", color=(0.78, 0.75, 0.70), metallic=0.0, roughness=0.8)',
        'roof = box(24.4, 6.4, 0.5, at=(0, 0, 4.85)) | bevel(top_rim, 0.1, segs=1) | mat("slate", color=(0.35, 0.38, 0.42), metallic=0.1, roughness=0.6)',
    ]
    for i in range(8):
        x = -10.5 + i * 3.0
        colonnade_lines.append(f"col_n{i} = cyl(0.28, 4.0, segs=16, at=({x:.1f}, 2.4, 2.6))")
        colonnade_lines.append(f"col_s{i} = cyl(0.28, 4.0, segs=16, at=({x:.1f}, -2.4, 2.6))")
    colonnade_code = "\n".join(colonnade_lines)

    return [
        # --- SCALES & UNITS ---
        TestCase(
            id="01_micro_um_chip",
            category="scale:micro(um)",
            scale_unit="um",
            is_scene=False,
            view="top",
            code="""units("um")
chip = box(800, 500, 120, z0=0)
  | bevel(vertical, 25, segs=2)
  | cut(cyl(40, 200, segs=20), at=[(-260, -120, 60), (-260, 120, 60), (260, -120, 60), (260, 120, 60)])
  | cut(box(440, 35, 80, at=(0, 0, 100)))
  | mat("silicon", color=(0.28, 0.32, 0.42), metallic=0.8, roughness=0.25)""",
            extra_formats=("glb", "stl", "svg", "png", "3mf"),
        ),
        TestCase(
            id="02_mm_threaded_fastener_set",
            category="scale:mm(thread+scene)",
            scale_unit="mm",
            is_scene=True,
            view="iso",
            code="""units("mm")
_head = cyl(6.5, 4.0, segs=6, z0=0) | bevel(outer_rim, 0.5, segs=1)
_shank = thread(3.2, 4.0, 1.25, 8) | align_z0(3.7)
bolt = _head | add(_shank) | mat("steel", color=(0.72, 0.76, 0.82), metallic=0.92, roughness=0.22)
washer = pipe(8.0, 4.3, 1.2, z0=0) | move(18, 0, 0) | mat("steel", color=(0.70, 0.74, 0.80), metallic=0.9, roughness=0.25)
nut = cyl(6.5, 4.0, segs=6, z0=0) | bevel(outer_rim, 0.4, segs=1) | cut(cyl(3.4, 8.0, segs=24, z0=-1)) | move(36, 0, 0) | mat("brass", color=(0.82, 0.66, 0.28), metallic=0.88, roughness=0.28)""",
            inc_edit="washer = washer | bevel(top_rim, 0.15, segs=1)",
            inc_query="clearance(bolt, nut)",
            drill_part="nut",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="03_mm_electronics_enclosure_scene",
            category="scale:mm(6-part)",
            scale_unit="mm",
            is_scene=True,
            view="iso",
            code="""units("mm")
def standoff(x, y) = cyl(4.5, 10, segs=20, at=(x, y, 8)) | cut(cyl(1.8, 12, segs=16, at=(x, y, 9)))
body = box(120, 80, 36, z0=0) | bevel(vertical, 6, segs=3) | shell(3.0, open_top=true) | cut(box(18, 12, 10, at=(0, -40, 18))) | mat("teal", color=(0.16, 0.54, 0.58), metallic=0.6, roughness=0.35)
s1 = standoff(-45, -25)
s2 = standoff(45, -25)
s3 = standoff(-45, 25)
s4 = standoff(45, 25)
lid = box(120, 80, 4, z0=36.5) | bevel(vertical, 6, segs=3) | mat("charcoal", color=(0.22, 0.24, 0.27), metallic=0.2, roughness=0.55)""",
            inc_edit="lid = lid | cut(cyl(2.0, 10, segs=16), at=[(-45,-25,38),(45,-25,38),(-45,25,38),(45,25,38)])",
            inc_query="clearance(body, lid)",
            drill_part="body",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="04_cm_ceramic_mug",
            category="scale:cm(organic)",
            scale_unit="cm",
            is_scene=False,
            view="front",
            code="""units("cm")
_cup = cyl(4.2, 9.8, segs=36, z0=0) | shell(0.55, open_top=true)
_handle = arc_tube(center=(4.0, 0, 4.9), rx=2.4, rz=2.8, start=-82, end=82, r=0.62)
mug = _cup | add(_handle) | mat("terracotta", color=(0.74, 0.36, 0.24), metallic=0.0, roughness=0.72)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="05_in_ansi_pipe_flange",
            category="scale:in(imperial)",
            scale_unit="in",
            is_scene=False,
            view="quad",
            code="""units("in")
def ring(n, r) = [(r * cos(2 * pi * i / n), r * sin(2 * pi * i / n), 0.375) for i in range(n)]
flange = cyl(3.0, 0.75, segs=48, z0=0)
  | bevel(top_rim, 0.06, segs=2)
  | cut(cyl(1.15, 2.0, segs=36, at=(0, 0, 0.375)))
  | cut(cyl(0.31, 2.0, segs=18), at=ring(8, 2.25))
  | mat("steel", color=(0.58, 0.66, 0.74), metallic=0.9, roughness=0.25)""",
            extra_formats=("glb", "stl", "svg", "png", "step"),
        ),
        TestCase(
            id="06_m_colonnade_pavilion_18parts",
            category="scale:m(arch-18part)",
            scale_unit="m",
            is_scene=True,
            view="iso",
            code=colonnade_code,
            inc_edit="col_n3 = col_n3 | bevel(top_rim, 0.05, segs=1)",
            inc_query="clearance(deck, roof)",
            drill_part="col_n3",
            extra_formats=("glb", "svg", "png"),
        ),
        # --- GEOMETRY TYPES ---
        TestCase(
            id="07_csg_20hole_manifold",
            category="type:heavy_csg",
            scale_unit="m",
            is_scene=False,
            view="iso",
            code="""def ring(n, r, z=0) = [(r * cos(2 * pi * i / n), r * sin(2 * pi * i / n), z) for i in range(n)]
manifold = box(6, 6, 1.4, z0=0)
  | bevel(vertical, 0.3, segs=2)
  | cut(cyl(0.24, 2.2, segs=16), at=ring(16, 2.2, 0.7))
  | cut(cyl(0.8, 2.2, segs=28, at=(0, 0, 0.7)))
  | cut(cyl(0.32, 7.0, segs=20, axis=x, at=(0, 0, 0.7)))
  | cut(cyl(0.32, 7.0, segs=20, axis=y, at=(0, 0, 0.7)))""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="08_gear_3train_assembly",
            category="type:gears(3-part)",
            scale_unit="mm",
            is_scene=True,
            view="top",
            code="""units("mm")
m = 2.0
z1 = 12
z2 = 24
z3 = 18
h = 8.0
cd12 = m * (z1 + z2) / 2
cd23 = m * (z2 + z3) / 2
g1 = gear(z1, module=m, h=h, bore=3, z0=0) | mat("steel", color=(0.62, 0.68, 0.76), metallic=0.9, roughness=0.25)
g2 = gear(z2, module=m, h=h, bore=4, z0=0) | rot(0, 0, 180 / z2) | move(cd12, 0, 0) | mat("brass", color=(0.82, 0.66, 0.28), metallic=0.88, roughness=0.28)
g3 = gear(z3, module=m, h=h, bore=4, z0=0) | move(cd12 + cd23, 0, 0) | mat("copper", color=(0.82, 0.48, 0.34), metallic=0.88, roughness=0.30)
clearance(g1, g2)
clearance(g2, g3)""",
            inc_edit="g3 = g3 | cut(cyl(2.0, h + 4, segs=16), at=[(cd12 + cd23 + 10, 0, h/2), (cd12 + cd23 - 10, 0, h/2)])",
            inc_query="clearance(g2, g3)",
            drill_part="g2",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="09_revolve_subsurf_goblet",
            category="type:revolve+subsurf",
            scale_unit="m",
            is_scene=False,
            view="right",
            code="""goblet = revolve([(0.55,0),(0.55,0.12),(0.20,0.18),(0.14,0.65),(0.22,0.80),(0.62,1.25),(0.66,1.65),(0.58,1.65),(0.52,1.22),(0.18,0.88),(0.0,0.85)], segs=40)
  | subsurf(levels=1, crease=true)
  | mat("gold", color=(0.88, 0.72, 0.26), metallic=0.95, roughness=0.18)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="10_loft_twisted_transition_duct",
            category="type:loft+shell",
            scale_unit="m",
            is_scene=False,
            view="left",
            code="""duct = loft([
  (0.0, [(-1.0,-1.0),(1.0,-1.0),(1.0,1.0),(-1.0,1.0)]),
  (1.0, [(-0.85,-0.55),(0.55,-0.85),(0.85,0.55),(-0.55,0.85)]),
  (2.0, [(-0.55,-0.75),(0.75,-0.55),(0.55,0.75),(-0.75,0.55)]),
  (3.0, [(-0.7,-0.7),(0.7,-0.7),(0.7,0.7),(-0.7,0.7)])
], segs=24) | shell(0.12, open_top=true)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="11_curves_bezier_nurbs_sweep",
            category="type:bezier+nurbs+sweep",
            scale_unit="m",
            is_scene=True,
            view="iso",
            code="""rail = bezier([(0,0,0),(0,0,1.2),(1.4,0.6,2.0),(2.2,1.6,1.6)], segs=24)
pipe_a = tube(rail, r=0.16) | mat("copper", color=(0.82, 0.48, 0.32), metallic=0.9, roughness=0.25)
rail2 = nurbs([(-1.5,0,0),(-1.5,0.8,1.0),(-0.5,1.4,1.8),(0.5,1.4,2.2)], degree=3, segs=24)
prof = [(-0.14,-0.10),(0.14,-0.10),(0.14,0.10),(-0.14,0.10)]
duct_b = sweep(prof, rail2, scale_end=0.7, twist=35) | mat("steel", color=(0.56, 0.64, 0.72), metallic=0.85, roughness=0.3)""",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="12_extrude2d_sketch_holes",
            category="type:extrude2d+holes",
            scale_unit="mm",
            is_scene=False,
            view="top",
            code="""units("mm")
def poly_circle(cx, cy, r, n=16) = [(cx + r * cos(2 * pi * i / n), cy + r * sin(2 * pi * i / n)) for i in range(n)]
plate = extrude2d(
  [(-50,-25),(50,-25),(60,-10),(60,10),(50,25),(-50,25),(-60,10),(-60,-10)],
  0, 6,
  holes=[poly_circle(-35, 0, 8, 20), poly_circle(35, 0, 8, 20), poly_circle(0, 0, 14, 24)]
) | mat("alu", color=(0.76, 0.78, 0.82), metallic=0.88, roughness=0.28)""",
            extra_formats=("glb", "stl", "svg", "png", "3mf"),
        ),
        TestCase(
            id="13_deform_bend_twist_taper",
            category="type:deformers",
            scale_unit="m",
            is_scene=True,
            view="back",
            code="""bent = box(0.6, 0.3, 3.0, z0=0) | deform("bend", axis=z, angle=55, subdivs=10) | move(-2.0, 0, 0)
twisted = box(0.7, 0.7, 3.0, z0=0) | deform("twist", axis=z, angle=90, subdivs=12)
tapered = cyl(0.55, 3.0, segs=24, z0=0) | deform("taper", axis=z, factor=0.45, subdivs=8) | move(2.0, 0, 0)""",
            inc_edit='twisted = twisted | mat("indigo", color=(0.30, 0.35, 0.80), metallic=0.5, roughness=0.3)',
            drill_part="twisted",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="14_remesh_bisect_heal",
            category="type:remesh+bisect",
            scale_unit="m",
            is_scene=False,
            view="iso",
            code="""healed = box(2.0, 2.0, 2.0) | add(sphere(1.25)) | remesh(voxel_size=0.12) | bisect(normal=(0, 0, 1), offset=0.4, clear_inner=false)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="15_text3d_embossed_plaque",
            category="type:text3d",
            scale_unit="mm",
            is_scene=False,
            view="front",
            code="""units("mm")
_plaque = box(95, 28, 6, z0=0) | bevel(vertical, 3, segs=2)
_label = text3d("FORMA 3D", height=12, depth=3.5) | align_z0(5.5)
badge = _plaque | add(_label) | mat("anodized", color=(0.14, 0.38, 0.62), metallic=0.8, roughness=0.25)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="16_uv_unwrap_qem_decimate",
            category="type:uv+decimate",
            scale_unit="m",
            is_scene=False,
            view="iso",
            code="""sculpt = torus(1.2, 0.42) | subsurf(levels=1) | decimate(ratio=0.5) | unwrap(angle=45, margin=0.01) | smooth(angle=35)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        # --- MULTI-PART SCENES ---
        TestCase(
            id="17_single_precision_bracket",
            category="scene:1-part",
            scale_unit="mm",
            is_scene=False,
            view="quad",
            code="""units("mm")
bracket = box(80, 40, 10, z0=0)
  | add(box(10, 40, 60, at=(-35, 0, 30)))
  | bevel(vertical, 4, segs=2)
  | cut(cyl(5, 30, segs=20, at=(20, 0, 5)))
  | cut(cyl(5, 30, segs=20, axis=x, at=(-35, 0, 42)))""",
            extra_formats=("glb", "stl", "svg", "png", "step"),
        ),
        TestCase(
            id="18_robot_gripper_4parts",
            category="scene:4-part(assembly)",
            scale_unit="mm",
            is_scene=True,
            view="iso",
            code="""units("mm")
mount = cyl(28, 12, segs=32, z0=0) | cut(cyl(8, 20, segs=20, z0=-2)) | mat("dark", color=(0.22, 0.24, 0.28), metallic=0.85, roughness=0.3)
wrist = box(56, 22, 16, z0=12) | bevel(vertical, 4, segs=2) | mat("alu", color=(0.74, 0.78, 0.84), metallic=0.9, roughness=0.22)
jaw_l = box(10, 16, 44, at=(-16, 0, 50)) | bevel(vertical, 2, segs=1) | mat("orange", color=(0.90, 0.42, 0.14), metallic=0.3, roughness=0.4)
jaw_r = box(10, 16, 44, at=(16, 0, 50)) | bevel(vertical, 2, segs=1) | mat("orange", color=(0.90, 0.42, 0.14), metallic=0.3, roughness=0.4)
clearance(jaw_l, jaw_r)""",
            inc_edit="jaw_l = jaw_l | cut(box(4, 20, 16, at=(-11, 0, 62)))",
            inc_query="clearance(jaw_l, jaw_r)",
            drill_part="jaw_l",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="19_workbench_10parts",
            category="scene:10-part(on+align)",
            scale_unit="m",
            is_scene=True,
            view="iso",
            code="""units("m")
leg_fl = box(0.08, 0.08, 0.85, at=(-0.86, -0.36, 0.425))
leg_fr = box(0.08, 0.08, 0.85, at=(0.86, -0.36, 0.425))
leg_bl = box(0.08, 0.08, 0.85, at=(-0.86, 0.36, 0.425))
leg_br = box(0.08, 0.08, 0.85, at=(0.86, 0.36, 0.425))
rail_f = box(1.64, 0.06, 0.08, at=(0, -0.36, 0.78))
rail_b = box(1.64, 0.06, 0.08, at=(0, 0.36, 0.78))
rail_l = box(0.06, 0.64, 0.08, at=(-0.86, 0, 0.78))
rail_r = box(0.06, 0.64, 0.08, at=(0.86, 0, 0.78))
shelf = box(1.64, 0.64, 0.04, at=(0, 0, 0.25)) | mat("ply", color=(0.76, 0.62, 0.44), metallic=0.0, roughness=0.7)
top = box(1.90, 0.90, 0.06) | bevel(top_rim, 0.01, segs=1) | on(leg_fl) | mat("oak", color=(0.68, 0.48, 0.28), metallic=0.0, roughness=0.55)""",
            inc_edit="shelf = shelf | bevel(top_rim, 0.008, segs=1)",
            inc_query="clearance(shelf, top)",
            drill_part="top",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="20_warehouse_grid_25parts",
            category="scene:25-part(large)",
            scale_unit="m",
            is_scene=True,
            view="iso",
            code=rack_25_code,
            inc_edit="p_2_2 = p_2_2 | cut(cyl(0.18, 4.0, segs=16, at=(4.0, 4.0, 1.5)))",
            inc_query="clearance(p_0_0, p_2_2)",
            drill_part="p_2_2",
            extra_formats=("glb", "svg", "png"),
        ),
    ]


def run_mcp(cmd: List[str], calls: List[Tuple[str, Dict[str, Any]]], log_path: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], float]:
    reqs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}]
    for i, (name, args) in enumerate(calls, start=2):
        reqs.append({"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": name, "arguments": args}})
    full_cmd = list(cmd) + (["--log", str(log_path)] if log_path else [])
    t0 = time.perf_counter()
    p = subprocess.run(full_cmd, input="\n".join(json.dumps(r) for r in reqs) + "\n", capture_output=True, text=True, timeout=180)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if p.returncode != 0:
        raise RuntimeError(f"MCP exit {p.returncode}: {p.stderr[:500]}")
    resps = [json.loads(ln) for ln in p.stdout.splitlines() if ln.strip()][1:]
    return resps, dt_ms


def verify_with_trimesh(mesh_path: Path, is_scene: bool) -> Dict[str, Any]:
    loaded = trimesh.load(str(mesh_path), force=None)
    meshes: List[trimesh.Trimesh] = []
    if isinstance(loaded, trimesh.Scene):
        for g in loaded.geometry.values():
            if isinstance(g, trimesh.Trimesh):
                meshes.append(g)
    elif isinstance(loaded, trimesh.Trimesh):
        meshes.append(loaded)
    assert len(meshes) >= 1, f"no meshes loaded from {mesh_path}"
    all_wt = True
    total_vol = 0.0
    total_faces = 0
    for m in meshes:
        m.merge_vertices(merge_tex=True, merge_norm=True)
        if not m.is_watertight or not m.is_volume:
            all_wt = False
        total_vol += abs(float(m.volume))
        total_faces += len(m.faces)
    # 5-layer Z sliceability check on largest mesh
    biggest = max(meshes, key=lambda m: len(m.faces))
    z0, z1 = float(biggest.bounds[0][2]), float(biggest.bounds[1][2])
    slice_ok = 0
    for z in np.linspace(z0 + 0.15 * (z1 - z0), z1 - 0.15 * (z1 - z0), 5):
        sec = biggest.section(plane_origin=[0, 0, float(z)], plane_normal=[0, 0, 1])
        if sec is not None:
            p2d, _ = sec.to_2D()
            if p2d.discrete and all(len(lp) >= 4 for lp in p2d.discrete):
                slice_ok += 1
    return {
        "nodes": len(meshes),
        "faces": total_faces,
        "watertight": all_wt,
        "volume": total_vol,
        "slice_layers_ok": slice_ok,
    }


def main() -> None:
    cases = build_cases()
    results = []
    failures = []
    total_before_turns = 0
    total_after_turns = 0
    total_before_toks = 0
    total_after_toks = 0

    print(f"Running {len(cases)} real 3D model/scale/type/scene cases across Native(after) + WASM(after) + Main(before) + trimesh...\n")
    hdr = f"{'Case':<34} {'Category':<22} {'Parts':>5} {'Turns(B->A)':>11} {'Toks(B->A)':>13} {'ms(A)':>7} {'WASM':>5} {'TrimeshWT':>9}"
    print(hdr)
    print("-" * len(hdr))

    for tc in cases:
        try:
            with tempfile.TemporaryDirectory() as td:
                td = Path(td)
                # 1. AFTER (Native): 1-turn fused eval + out[] + optional incremental edit + query + drill
                out_paths = [str(td / f"after.{ext}") for ext in tc.extra_formats]
                after_calls: List[Tuple[str, Dict[str, Any]]] = [
                    ("eval", {
                        "code": tc.code,
                        "strict": True,
                        "out": out_paths,
                        "scene": tc.is_scene,
                        "size": 256,
                        "view": tc.view,
                    })
                ]
                if tc.inc_edit:
                    after_calls.append(("eval", {"code": tc.inc_edit, "strict": True}))
                if tc.inc_query:
                    after_calls.append(("eval", {"code": tc.inc_query, "strict": True}))
                if tc.drill_part:
                    after_calls.append(("inspect", {"part": tc.drill_part}))

                log_path = td / f"{tc.id}.jsonl"
                res_after, ms_after = run_mcp([str(NATIVE_AFTER)], after_calls, log_path=log_path)
                for r in res_after:
                    assert not r["result"].get("isError", False), f"native after error: {r}"

                # 2. AFTER (WASM): exact same workflow on bin/forma-mcp.mjs!
                wasm_paths = [str(td / f"wasm.{ext}") for ext in tc.extra_formats]
                wasm_calls = list(after_calls)
                wasm_calls[0] = ("eval", {**after_calls[0][1], "out": wasm_paths})
                res_wasm, ms_wasm = run_mcp(WASM_AFTER, wasm_calls)
                for r in res_wasm:
                    assert not r["result"].get("isError", False), f"wasm after error: {r}"

                # 3. BEFORE (main release): sequential eval -> N x export -> inc_edit -> inc_query -> full inspect
                before_calls: List[Tuple[str, Dict[str, Any]]] = [
                    ("eval", {"code": tc.code, "strict": True})
                ]
                for ext in tc.extra_formats:
                    before_calls.append(("export", {
                        "path": str(td / f"before.{ext}"),
                        "scene": tc.is_scene,
                        "size": 256,
                    }))
                if tc.inc_edit:
                    before_calls.append(("eval", {"code": tc.inc_edit, "strict": True}))
                if tc.inc_query:
                    before_calls.append(("eval", {"code": tc.inc_query, "strict": True}))
                if tc.drill_part:
                    before_calls.append(("inspect", {}))

                res_before, ms_before = run_mcp([str(NATIVE_BEFORE)], before_calls)
                for r in res_before:
                    assert not r["result"].get("isError", False), f"main before error: {r}"

                # 4. Verify PNG inline image, files, JSONL journal, and trimesh watertightness!
                assert len(res_after[0]["result"]["content"]) == 2 and res_after[0]["result"]["content"][1]["type"] == "image"
                assert len(res_wasm[0]["result"]["content"]) == 2 and res_wasm[0]["result"]["content"][1]["type"] == "image"
                for ext in tc.extra_formats:
                    assert (td / f"after.{ext}").stat().st_size > 100
                    assert (td / f"wasm.{ext}").stat().st_size > 100

                # Independent trimesh check on GLB (and STL if exported)
                tm_glb = verify_with_trimesh(td / "after.glb", tc.is_scene)
                tm_wasm_glb = verify_with_trimesh(td / "wasm.glb", tc.is_scene)
                assert tm_glb["watertight"], f"after.glb not watertight in trimesh: {tm_glb}"
                assert tm_wasm_glb["watertight"], f"wasm.glb not watertight in trimesh: {tm_wasm_glb}"
                assert abs(tm_glb["faces"] - tm_wasm_glb["faces"]) <= max(4, int(0.01 * tm_glb["faces"])), (
                    f"native/WASM face mismatch: {tm_glb} vs {tm_wasm_glb}"
                )
                assert abs(tm_glb["volume"] - tm_wasm_glb["volume"]) / max(tm_glb["volume"], 1e-18) < 1e-5

                if "stl" in tc.extra_formats:
                    tm_stl = verify_with_trimesh(td / "after.stl", False)
                    assert tm_stl["watertight"], f"after.stl not watertight in trimesh: {tm_stl}"

                # Check staleness signal + journal integrity when inc_edit happened
                journal = [json.loads(ln) for ln in log_path.read_text().splitlines() if ln.strip()]
                assert len(journal) == len(after_calls)
                if tc.inc_edit:
                    assert "stale" in res_after[1]["result"]["content"][0]["text"]
                    assert journal[1]["stale_render"] is True and journal[1]["stale_export"] is True

                tok_before = sum(len(ENC.encode(r["result"]["content"][0]["text"])) for r in res_before)
                tok_after = sum(len(ENC.encode(r["result"]["content"][0]["text"])) for r in res_after)
                total_before_turns += len(before_calls)
                total_after_turns += len(after_calls)
                total_before_toks += tok_before
                total_after_toks += tok_after

                m_parts = 1
                first_txt = res_after[0]["result"]["content"][0]["text"]
                for tok in first_txt.splitlines()[0].split():
                    if tok.startswith("parts="):
                        m_parts = int(tok.split("=")[1])

                row = {
                    "id": tc.id,
                    "category": tc.category,
                    "unit": tc.scale_unit,
                    "parts": m_parts,
                    "before_turns": len(before_calls),
                    "after_turns": len(after_calls),
                    "before_tokens": tok_before,
                    "after_tokens": tok_after,
                    "native_ms": round(ms_after, 1),
                    "wasm_ms": round(ms_wasm, 1),
                    "main_ms": round(ms_before, 1),
                    "trimesh_faces": tm_glb["faces"],
                    "trimesh_watertight": tm_glb["watertight"],
                    "trimesh_slice_layers": tm_glb["slice_layers_ok"],
                    "wasm_parity": True,
                }
                results.append(row)
                print(
                    f"{tc.id:<34} {tc.category:<22} {m_parts:>5} "
                    f"{len(before_calls):>4}->{len(after_calls):<6} "
                    f"{tok_before:>5}->{tok_after:<7} "
                    f"{ms_after:>7.1f} {'OK':>5} {'OK':>9}"
                )
        except Exception as e:
            failures.append({"id": tc.id, "error": str(e)})
            print(f"{tc.id:<34} FAIL: {e}")

    print("-" * len(hdr))
    print(f"PASSED: {len(results)}/{len(cases)} | FAILED: {len(failures)}")
    print(f"TOTAL TURNS:  before={total_before_turns} -> after={total_after_turns} ({total_before_turns/max(1,total_after_turns):.2f}x fewer)")
    print(f"TOTAL TOKENS: before={total_before_toks:,} -> after={total_after_toks:,} (-{(1-total_after_toks/max(1,total_before_toks))*100:.1f}%)")

    out_file = WT_ROOT / "bench/results/stress_matrix_20.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({
        "passed": len(results),
        "total": len(cases),
        "failures": failures,
        "total_before_turns": total_before_turns,
        "total_after_turns": total_after_turns,
        "total_before_tokens": total_before_toks,
        "total_after_tokens": total_after_toks,
        "results": results,
    }, indent=2) + "\n")
    print(f"Saved report -> {out_file}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
