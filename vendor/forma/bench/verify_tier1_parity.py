#!/usr/bin/env python3
"""
Tier 1 1:1 Blender Parity, Quality, Token-Budget, and UV Autoresearch Benchmark Suite.
Verifies EVERY Tier 1 capability against Stock Blender 5.3 + trimesh + tiktoken o200k.
"""
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import tiktoken
import trimesh

ROOT = Path(__file__).resolve().parent.parent
FORMA = str(ROOT / "target" / "release" / "forma")
FORMA_MCP = str(ROOT / "target" / "release" / "forma-mcp")
BLENDER = os.environ.get("BLENDER_BIN", "/Applications/Blender.app/Contents/MacOS/Blender")
ENC = tiktoken.get_encoding("o200k_base")


def run_forma(code: str, out_glb: Path | None = None, scene: bool = False):
    cmd = [FORMA, "eval", "--strict"]
    if scene:
        cmd.append("--scene")
    if out_glb:
        cmd += ["--out", str(out_glb)]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, input=code, text=True, capture_output=True, timeout=30)
    ms = (time.perf_counter() - t0) * 1000.0
    assert r.returncode == 0, f"forma failed:\n{r.stderr}\n{r.stdout}"
    return r.stdout, ms


def load_mesh(p: Path, merge: bool = True) -> trimesh.Trimesh:
    m = trimesh.load(str(p), force=None)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate([g for g in m.dump() if isinstance(g, trimesh.Trimesh)])
    if merge:
        m.merge_vertices()
    return m


def check_1_mcp_budget():
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "inspect", "arguments": {"topic": "deform"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "inspect", "arguments": {"topic": "uv"}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "inspect", "arguments": {"topic": "curves"}}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "inspect", "arguments": {"topic": "remesh"}}},
    ]
    r = subprocess.run([FORMA_MCP], input="\n".join(json.dumps(x) for x in reqs) + "\n", text=True, capture_output=True)
    assert r.returncode == 0, r.stderr
    resps = [json.loads(l) for l in r.stdout.strip().splitlines()]
    tools_json = json.dumps(resps[1]["result"]["tools"], separators=(",", ":"))
    toks = len(ENC.encode(tools_json))
    assert toks < 800, f"MCP schema budget exceeded: {toks} >= 800!"
    for idx in [2, 3, 4, 5]:
        assert not resps[idx]["result"]["isError"], resps[idx]
    print(f"PASS 1/8 [MCP Budget]: tools/list = {toks} o200k tokens (< 800!) + all progressive topics OK")
    return toks


def check_2_smooth_normals(td: Path):
    p_flat = td / "cyl_flat.glb"
    p_smooth = td / "cyl_smooth.glb"
    run_forma("c = cyl(1.0, 2.0, segs=32) | flat()", p_flat)
    run_forma("c = cyl(1.0, 2.0, segs=32) | smooth(35, weighted=true)", p_smooth)
    mf = load_mesh(p_flat, merge=False)
    ms = load_mesh(p_smooth, merge=False)
    # Welded smooth cylinder should have fewer vertices than fully unindexed flat cylinder
    assert len(ms.vertices) < len(mf.vertices), f"smooth verts {len(ms.vertices)} not < flat {len(mf.vertices)}"
    ms_geo = load_mesh(p_smooth, merge=True)
    assert ms_geo.is_watertight
    # Verify in Blender 5.3 that smooth normals & UVMap load cleanly
    py = f"""
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath={str(p_smooth)!r})
o = [x for x in bpy.data.objects if x.type=='MESH'][0]
print("BL_SMOOTH_OK", len(o.data.vertices), len(o.data.polygons), len(o.data.uv_layers))
"""
    rb = subprocess.run([BLENDER, "--background", "--factory-startup", "--python-expr", py], text=True, capture_output=True)
    assert "BL_SMOOTH_OK" in rb.stdout, rb.stderr
    print(f"PASS 2/8 [Smooth/Weighted Normals]: flat={len(mf.vertices)}V -> smooth={len(ms.vertices)}V (welded, WT=True, Blender import OK)")


def check_3_scene_graph(td: Path):
    p_scene = td / "room_scene.glb"
    code = """
desk = box(2.0, 1.0, 0.8, z0=0) | mat("wood", color=(0.55, 0.36, 0.22), metallic=0.0, roughness=0.7)
monitor = box(0.7, 0.08, 0.45) | on(desk) | move(0, 0.2, 0.05) | mat("matte_black", color=(0.1, 0.1, 0.12), metallic=0.2, roughness=0.5)
lamp = cyl(0.12, 0.4, segs=24) | on(desk) | move(0.65, 0.15, 0) | mat("brass", color=(0.85, 0.7, 0.3), metallic=0.9, roughness=0.25)
"""
    run_forma(code, p_scene, scene=True)
    py = f"""
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath={str(p_scene)!r})
names = sorted(o.name for o in bpy.data.objects if o.type=='MESH')
print("BL_SCENE_NODES", names)
"""
    rb = subprocess.run([BLENDER, "--background", "--factory-startup", "--python-expr", py], text=True, capture_output=True)
    assert "['desk', 'lamp', 'monitor']" in rb.stdout, f"Scene nodes mismatch: {rb.stdout} {rb.stderr}"
    print("PASS 3/8 [Multi-Object glTF Scene Graph]: Blender imported 3 distinct named nodes ['desk', 'lamp', 'monitor']")


def check_4_solidify(td: Path):
    p = td / "l_solidify.glb"
    code = """
lshape = extrude2d([(0,0), (3,0), (3,1), (1,1), (1,3), (0,3)], 0.0, 1.2)
  | solidify(0.16, offset=-1.0, open_top=true)
"""
    out, ms = run_forma(code, p)
    m = load_mesh(p)
    assert m.is_watertight and "WT=ok" in out and "NM=0" in out, out
    print(f"PASS 4/8 [True Normal-Offset Solidify]: concave L-shape hollow shell WT=ok NM=0 vol={abs(m.volume):.3f} ({ms:.1f}ms)")


def check_5_deformers_vs_blender(td: Path):
    # Test all 5 deformers in Forma
    cases = [
        ("bend",    "b = box(4.0, 0.6, 0.4) | deform(\"bend\", axis=x, angle=90)"),
        ("twist",   "b = box(0.6, 0.6, 3.0) | deform(\"twist\", axis=z, angle=90)"),
        ("taper",   "b = box(1.0, 1.0, 2.0) | deform(\"taper\", axis=z, factor=-0.5)"),
        ("curve",   "p = bezier([(0,0,0), (1,0,1.2), (2.5,0.8,1.2), (3.5,0,0)], segs=24)\nb = box(3.5, 0.3, 0.3) | deform(\"curve\", path=p, axis=x)"),
        ("lattice", "b = box(2,2,2) | deform(\"lattice\", corners=[(-1,-1,-1),(1,-1,-1),(-1,1,-1),(1,1,-1),(-0.5,-0.5,1),(0.5,-0.5,1),(-0.5,0.5,1),(0.5,0.5,1)])"),
    ]
    forma_vols = {}
    for name, code in cases:
        p = td / f"def_{name}.glb"
        out, ms = run_forma(code, p)
        m = load_mesh(p)
        assert m.is_watertight and "WT=ok" in out and "NM=0" in out, f"{name} failed: {out}"
        forma_vols[name] = (abs(m.volume), ms, tuple(round(x, 3) for x in m.extents))

    # 1:1 Blender parity check on TWIST (box 0.6x0.6x3.0 twisted 90 deg around Z -> volume MUST match 1.080!)
    bl_twist = td / "bl_twist.glb"
    py = f"""
import bpy, math
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=1.0)
o = bpy.context.active_object
o.scale = (0.6, 0.6, 3.0)
bpy.ops.object.transform_apply(scale=True)
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.subdivide(number_cuts=12)
bpy.ops.object.mode_set(mode='OBJECT')
m = o.modifiers.new('Tw', 'SIMPLE_DEFORM')
m.deform_method = 'TWIST'
m.deform_axis = 'Z'
m.angle = math.radians(90.0)
bpy.ops.object.modifier_apply(modifier=m.name)
bpy.ops.export_scene.gltf(filepath={str(bl_twist)!r}, export_format='GLB', export_yup=False)
"""
    subprocess.run([BLENDER, "--background", "--factory-startup", "--python-expr", py], check=True, capture_output=True)
    mb = load_mesh(bl_twist)
    vol_diff_pct = abs(forma_vols["twist"][0] - abs(mb.volume)) / abs(mb.volume) * 100.0
    assert vol_diff_pct < 2.0, f"Twist parity mismatch: forma={forma_vols['twist'][0]} vs blender={abs(mb.volume)}"
    print(f"PASS 5/8 [Deformers 5/5]: bend/twist/taper/curve/lattice all WT=ok NM=0 | Twist 1:1 Blender vol delta = {vol_diff_pct:.2f}%")


def check_6_curves_and_holes(td: Path):
    # 2D polygon with 2 inner holes (no booleans!)
    p_holes = td / "floorplan_holes.glb"
    code_h = """
plan = extrude2d(
  [(0,0), (6,0), (6,4), (0,4)], 0.0, 0.5,
  holes=[[(1,1), (2.5,1), (2.5,3), (1,3)], [(3.5,1), (5,1), (5,3), (3.5,3)]]
)
"""
    out_h, ms_h = run_forma(code_h, p_holes)
    mh = load_mesh(p_holes)
    # Exact analytical volume = (6*4 - 1.5*2 - 1.5*2) * 0.5 = (24 - 6) * 0.5 = 9.0
    assert mh.is_watertight and abs(abs(mh.volume) - 9.0) < 1e-3, f"holes vol={mh.volume}"

    # NURBS + tapered twisted 3D rail sweep
    p_sweep = td / "nurbs_sweep.glb"
    code_s = """
rail = nurbs([(0,0,0), (0,0,1.2), (1.0,0.6,2.2), (2.2,0.0,2.8)], degree=3, segs=28)
arch = sweep([(-0.2,-0.15), (0.2,-0.15), (0.2,0.15), (-0.2,0.15)], rail, scale_end=0.45, twist=120)
"""
    out_s, ms_s = run_forma(code_s, p_sweep)
    msw = load_mesh(p_sweep)
    assert msw.is_watertight and "WT=ok" in out_s and "NM=0" in out_s
    print(f"PASS 6/8 [2D Holes + NURBS Taper/Twist Sweep]: holes vol={abs(mh.volume):.3f} (exact 9.000, {ms_h:.1f}ms) | NURBS sweep WT=ok ({ms_s:.1f}ms)")


def check_7_uv_benchmark(td: Path):
    uv_cases = [
        ("box",       "m = box(2, 1.5, 1) | unwrap(45, 0.01)"),
        ("flange",    "m = box(4, 2, 0.4) | cut(cyl(0.5, 1)) | cut(cyl(0.25, 1), at=[(-1.4,-0.5,0),(-1.4,0.5,0),(1.4,-0.5,0),(1.4,0.5,0)]) | unwrap(45, 0.01)"),
        ("enclosure", "m = box(2.4, 1.6, 1.0, z0=0) | bevel(vertical, 0.2, segs=3) | shell(0.15) | unwrap(45, 0.01)"),
        ("bevel_cyl", "m = cyl(1.0, 2.0, segs=32) | bevel(top_rim, 0.15, segs=3) | unwrap(45, 0.01)"),
        ("sphere",    "m = sphere(1.0) | unwrap(45, 0.01)"),
        ("mug",       "b = cyl(0.5, 1.0, segs=24, z0=0) | shell(0.08)\nh = arc_tube(center=(0.48,0,0.5), rx=0.25, rz=0.28, r=0.06)\nm = b | add(h) | unwrap(45, 0.01)"),
    ]
    utils, stretches, times_ms = [], [], []
    print("\n--- CHECK 7/8 [LSCM UV UNWRAP + MAXRECTS PACKING BENCHMARK] ---")
    for name, code in uv_cases:
        p = td / f"uv_{name}.glb"
        out, ms = run_forma(code, p)
        m_stat = re.search(r"uv: charts=(\d+) util=([\d.]+)% stretch=([\d.]+) inv=(\d+)", out)
        assert m_stat, f"Missing UV note in output: {out}"
        charts, util, stretch, inv = int(m_stat.group(1)), float(m_stat.group(2)), float(m_stat.group(3)), int(m_stat.group(4))
        # Read raw TEXCOORD_0 float32 UVs directly from GLB BIN chunk
        raw = p.read_bytes()
        jlen = int.from_bytes(raw[12:16], "little")
        gltf = json.loads(raw[20:20 + jlen].decode())
        bin_start = 20 + jlen + 8
        uv_acc = gltf["accessors"][gltf["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"]]
        uv_bv = gltf["bufferViews"][uv_acc["bufferView"]]
        off = bin_start + uv_bv.get("byteOffset", 0) + uv_acc.get("byteOffset", 0)
        uv_arr = np.frombuffer(raw[off:off + uv_acc["count"] * 8], dtype=np.float32).reshape(-1, 2)
        assert uv_arr.min() >= -1e-4 and uv_arr.max() <= 1.0 + 1e-4, f"UV OOB [{uv_arr.min()}, {uv_arr.max()}]"
        utils.append(util)
        stretches.append(stretch)
        times_ms.append(ms)
        print(f"  {name:12s} | charts={charts:3d} | util={util:5.1f}% | stretch={stretch:.3f} | inv={inv:2d} | {ms:5.1f}ms")
    mean_u = sum(utils) / len(utils)
    mean_s = sum(stretches) / len(stretches)
    tot_ms = sum(times_ms)
    print(f"  UV SUMMARY   | Mean Util = {mean_u:.2f}% | Mean Stretch = {mean_s:.3f} | Total = {tot_ms:.1f}ms")
    return mean_u, mean_s, tot_ms


def check_8_remesh_and_bisect(td: Path):
    # Remesh an overlapping union without boolean -> watertight quad-dominant solid!
    p_rem = td / "remesh.glb"
    out_r, ms_r = run_forma("a = box(1.6, 1.6, 1.6) | add(sphere(1.05)) | remesh(0.12)", p_rem)
    mr = load_mesh(p_rem)
    assert mr.is_watertight and "WT=ok" in out_r and "NM=0" in out_r, out_r

    # Bisect sphere at Z=0 -> exact hemisphere!
    p_bi = td / "bisect.glb"
    out_b, ms_b = run_forma("s = sphere(1.0) | bisect((0,0,1), 0.0)", p_bi)
    mb = load_mesh(p_bi)
    expected_hemi = 0.5 * (4.0 / 3.0 * math.pi)
    err_pct = abs(abs(mb.volume) - expected_hemi) / expected_hemi * 100.0
    assert mb.is_watertight and err_pct < 3.0, f"bisect hemi vol={mb.volume} err={err_pct}%"
    print(f"PASS 8/8 [Surface Nets Remesh + Bisect]: remesh WT=ok ({len(mr.faces)}F, {ms_r:.1f}ms) | bisect hemi err={err_pct:.2f}% ({ms_b:.1f}ms)")


def main():
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        check_1_mcp_budget()
        check_2_smooth_normals(td)
        check_3_scene_graph(td)
        check_4_solidify(td)
        check_5_deformers_vs_blender(td)
        check_6_curves_and_holes(td)
        check_7_uv_benchmark(td)
        check_8_remesh_and_bisect(td)
        print("\nALL 8/8 TIER-1 PARITY & QUALITY GATES PASSED!")


if __name__ == "__main__":
    main()
