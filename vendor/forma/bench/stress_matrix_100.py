#!/usr/bin/env python3
"""
100-Case Diverse 3D Model Size / Type / Scene Stress & Parity Benchmark.

Spans:
  - 6 physical scales & units: um (micro), mm, cm, in, m, ft (6 orders of magnitude)
  - All Forma kernel subsystems: CSG booleans, batch hole rings, involute gears,
    revolve, loft, bezier/nurbs/sweep, extrude2d+holes, shell, bevel, subsurf,
    bend/twist/taper/lattice deformers, remesh, bisect, text3d, unwrap, decimate,
    threads, mirror, linear/radial arrays, relational on()/align()
  - Scenes from 1 part up to 30 parts, all 7 named views, 7 export formats
    (.glb, .stl, .3mf, .step, .obj, .svg, .png), stateful checkpoints/rollbacks,
    incremental edits, read-only spatial queries, and `--log` JSONL journals.

Every case is independently verified on:
  1. Native `forma-mcp` (`feat/sagent-mcp-ergonomics` release)
  2. WASM `bin/forma-mcp.mjs` (`wasm/forma.wasm`) cross-runtime parity
  3. Before (`main` release `forma-mcp`) for exact turns, `o200k_base` tokens, and ms deltas
  4. Independent `trimesh` watertightness, cross-ISA volume parity, and 5-layer Z-slicing
"""
from __future__ import annotations

import json
import statistics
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

from stress_matrix_scenes import (
    ENC,
    MAIN_ROOT,
    NATIVE_AFTER,
    NATIVE_BEFORE,
    WASM_AFTER,
    WT_ROOT,
    TestCase,
    build_cases as build_base_20,
    run_mcp,
    verify_with_trimesh,
)


def build_extra_80() -> List[TestCase]:
    cases: List[TestCase] = []

    # =========================================================================
    # 21-30: Precision Mechanical & Fasteners (mm / in, 1-5 parts)
    # =========================================================================
    cases.extend([
        TestCase(
            id="21_mm_socket_cap_screw",
            category="mech:fastener",
            scale_unit="mm",
            is_scene=False,
            view="iso",
            code="""units("mm")
_head = cyl(5.0, 6.0, segs=28, z0=0) | bevel(top_rim, 0.4, segs=1) | cut(cyl(2.8, 4.0, segs=6, z0=-0.5))
_shank = thread(2.4, 3.0, 1.0, 10) | align_z0(5.6)
screw = _head | add(_shank) | mat("oxide", color=(0.18, 0.20, 0.24), metallic=0.9, roughness=0.35)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="22_mm_clevis_yoke",
            category="mech:clevis",
            scale_unit="mm",
            is_scene=False,
            view="front",
            code="""units("mm")
yoke = box(40, 24, 36, z0=0)
  | bevel(vertical, 4, segs=2)
  | cut(box(18, 30, 26, at=(0, 0, 24)))
  | cut(cyl(5.5, 46, segs=24, axis=x, at=(0, 0, 24)))
  | cut(cyl(6.0, 16, segs=24, at=(0, 0, 4)))""",
            extra_formats=("glb", "stl", "svg", "png", "step"),
        ),
        TestCase(
            id="23_mm_pillow_block",
            category="mech:bearing",
            scale_unit="mm",
            is_scene=False,
            view="iso",
            code="""units("mm")
_base = box(90, 32, 14, z0=0) | bevel(vertical, 4, segs=2)
_boss = cyl(24, 32, segs=32, axis=y, at=(0, 0, 30))
block = _base | add(_boss)
  | cut(cyl(14, 40, segs=32, axis=y, at=(0, 0, 30)))
  | cut(cyl(4.5, 22, segs=18), at=[(-34, 0, 7), (34, 0, 7)])""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="24_mm_spoked_flywheel",
            category="mech:flywheel",
            scale_unit="mm",
            is_scene=False,
            view="top",
            code="""units("mm")
_rim = pipe(50, 40, 14, z0=0)
_hub = cyl(14, 18, segs=28, z0=-2)
_spokes = box(44, 6, 8, at=(22, 0, 7)) | radial(4, r=0, axis=z)
flywheel = _rim | add(_hub) | add(_spokes) | cut(cyl(6, 26, segs=24, z0=-5))""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="25_mm_countersunk_plate",
            category="mech:plate",
            scale_unit="mm",
            is_scene=False,
            view="top",
            code="""units("mm")
pts = [(-30,-20,6), (30,-20,6), (-30,20,6), (30,20,6)]
cpts = [(-30,-20,10.5), (30,-20,10.5), (-30,20,10.5), (30,20,10.5)]
plate = box(84, 64, 12, z0=0) | bevel(vertical, 5, segs=2)
  | cut(cyl(3.2, 18, segs=18), at=pts)
  | cut(cyl(6.2, 5, segs=20), at=cpts)""",
            extra_formats=("glb", "stl", "svg", "png", "3mf"),
        ),
        TestCase(
            id="26_in_shaft_coupling",
            category="mech:imperial",
            scale_unit="in",
            is_scene=False,
            view="iso",
            code="""units("in")
coupling = cyl(1.25, 2.5, segs=36, z0=0)
  | bevel(outer_rim, 0.08, segs=1)
  | cut(cyl(0.5, 3.2, segs=28, z0=-0.3))
  | cut(box(0.18, 0.35, 3.2, at=(0, 0.52, 1.25)))
  | cut(cyl(0.14, 3.0, segs=16, axis=x), at=[(0, 0.88, 0.65), (0, 0.88, 1.85)])""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="27_mm_flanged_spool",
            category="mech:revolve",
            scale_unit="mm",
            is_scene=False,
            view="right",
            code="""units("mm")
spool = revolve([(30,0),(30,5),(14,5),(14,35),(30,35),(30,40)], segs=36)
  | cut(cyl(8, 48, segs=24, z0=-4))
  | cut(cyl(4, 12, segs=16), at=[(22,0,2),(0,22,2),(-22,0,2),(0,-22,2)])""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="28_mm_hydraulic_block",
            category="mech:csg",
            scale_unit="mm",
            is_scene=False,
            view="iso",
            code="""units("mm")
block = box(60, 48, 48, z0=0) | bevel(vertical, 3, segs=1)
  | cut(cyl(6, 70, segs=24, axis=x, at=(0, 0, 24)))
  | cut(cyl(5, 56, segs=24, axis=y, at=(-14, 0, 24)))
  | cut(cyl(5, 56, segs=24, axis=y, at=(14, 0, 24)))
  | cut(cyl(5, 34, segs=24, at=(0, 0, 34)))""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="29_mm_slide_rail_pair",
            category="mech:assembly(2p)",
            scale_unit="mm",
            is_scene=True,
            view="iso",
            code="""units("mm")
rail = extrude2d([(-14,0),(14,0),(10,8),(-10,8)], 0, 100) | rot(90, 0, 0) | mat("steel", color=(0.6,0.65,0.72), metallic=0.9, roughness=0.25)
carriage = box(36, 30, 14, at=(0, -50, 16)) | bevel(vertical, 2, segs=1) | mat("alu", color=(0.78,0.80,0.84), metallic=0.88, roughness=0.25)
clearance(rail, carriage)""",
            inc_edit="carriage = carriage | cut(cyl(3, 20, segs=16), at=[(-12,-50,16),(12,-50,16)])",
            inc_query="clearance(rail, carriage)",
            drill_part="carriage",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="30_mm_bolted_flange_joint_5p",
            category="mech:assembly(5p)",
            scale_unit="mm",
            is_scene=True,
            view="iso",
            code="""units("mm")
flange_a = cyl(40, 10, segs=36, z0=0) | cut(cyl(16, 16, segs=24, z0=-3)) | cut(cyl(4.5, 16, segs=16), at=[(-28,0,5),(28,0,5),(0,-28,5),(0,28,5)])
gasket = pipe(38, 16.5, 2, z0=10.2) | mat("rubber", color=(0.15,0.16,0.18), metallic=0.0, roughness=0.85)
flange_b = cyl(40, 10, segs=36, z0=12.4) | cut(cyl(16, 16, segs=24, z0=10)) | cut(cyl(4.5, 16, segs=16), at=[(-28,0,17.4),(28,0,17.4),(0,-28,17.4),(0,28,17.4)])
bolt_l = cyl(4.0, 30, segs=16, at=(-28, 0, 11.2))
bolt_r = cyl(4.0, 30, segs=16, at=(28, 0, 11.2))
clearance(flange_a, gasket)""",
            inc_edit="flange_b = flange_b | bevel(top_rim, 1.0, segs=1)",
            inc_query="clearance(flange_a, flange_b)",
            drill_part="flange_b",
            extra_formats=("glb", "svg", "png"),
        ),
    ])

    # =========================================================================
    # 31-40: Gears, Pulleys & Drivetrain Assemblies (mm, 1-6 parts)
    # =========================================================================
    cases.extend([
        TestCase(
            id="31_mm_gear_16t_lightened",
            category="gear:single",
            scale_unit="mm",
            is_scene=False,
            view="top",
            code="""units("mm")
def ring(n, r, z=0) = [(r * cos(2 * pi * i / n), r * sin(2 * pi * i / n), z) for i in range(n)]
g = gear(16, module=2.0, h=8.0, bore=4.0, z0=0) | cut(cyl(2.2, 12, segs=16), at=ring(4, 10, 4))""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="32_mm_gear_36t_fine",
            category="gear:fine",
            scale_unit="mm",
            is_scene=False,
            view="top",
            code="""units("mm")
g = gear(36, module=1.5, h=6.0, bore=6.0, z0=0) | mat("brass", color=(0.84,0.68,0.28), metallic=0.9, roughness=0.25)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="33_mm_gear_9t_hubbed",
            category="gear:hubbed",
            scale_unit="mm",
            is_scene=False,
            view="iso",
            code="""units("mm")
_g = gear(9, module=2.5, h=10.0, bore=0, z0=0)
_hub = cyl(7.5, 8.0, segs=24, z0=9.5)
pinion = _g | add(_hub) | cut(cyl(3.0, 24.0, segs=20, z0=-2))""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="34_mm_gear_pair_3to1",
            category="gear:pair(2p)",
            scale_unit="mm",
            is_scene=True,
            view="top",
            code="""units("mm")
m = 2.0
z1 = 10
z2 = 30
cd = m * (z1 + z2) / 2
p = gear(z1, module=m, h=8, bore=3, z0=0)
w = gear(z2, module=m, h=8, bore=5, z0=0) | rot(0, 0, 180 / z2) | move(cd, 0, 0)
clearance(p, w)""",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="35_mm_gear_odd_pair",
            category="gear:odd_pair(2p)",
            scale_unit="mm",
            is_scene=True,
            view="top",
            code="""units("mm")
m = 2.0
z1 = 13
z2 = 21
cd = m * (z1 + z2) / 2
g1 = gear(z1, module=m, h=7, bore=3, z0=0)
g2 = gear(z2, module=m, h=7, bore=4, z0=0) | move(cd, 0, 0)
clearance(g1, g2)""",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="36_mm_gear_4train",
            category="gear:train(4p)",
            scale_unit="mm",
            is_scene=True,
            view="top",
            code="""units("mm")
m = 1.8
h = 6.0
c1 = m * (12 + 18) / 2
c2 = c1 + m * (18 + 12) / 2
c3 = c2 + m * (12 + 24) / 2
g1 = gear(12, module=m, h=h, bore=3, z0=0)
g2 = gear(18, module=m, h=h, bore=3, z0=0) | rot(0, 0, 180/18) | move(c1, 0, 0)
g3 = gear(12, module=m, h=h, bore=3, z0=0) | move(c2, 0, 0)
g4 = gear(24, module=m, h=h, bore=4, z0=0) | rot(0, 0, 180/24) | move(c3, 0, 0)""",
            inc_edit="g4 = g4 | cut(cyl(2.0, h+4, segs=16), at=[(c3+12,0,h/2),(c3-12,0,h/2)])",
            inc_query="clearance(g3, g4)",
            drill_part="g4",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="37_mm_compound_gearbox_6p",
            category="gear:compound(6p)",
            scale_unit="mm",
            is_scene=True,
            view="iso",
            code="""units("mm")
m = 2.0
cd = m * (12 + 24) / 2
g1 = gear(12, module=m, h=8, bore=3, z0=0)
g2 = gear(24, module=m, h=8, bore=4, z0=0) | rot(0, 0, 180/24) | move(cd, 0, 0)
g3 = gear(12, module=m, h=8, bore=4, z0=10) | move(cd, 0, 0)
g4 = gear(24, module=m, h=8, bore=4, z0=10) | rot(0, 0, 180/24)
s1 = cyl(2.8, 28, segs=20, z0=-4)
s2 = cyl(3.8, 28, segs=20, at=(cd, 0, 10))""",
            inc_edit="s1 = s1 | bevel(top_rim, 0.3, segs=1)",
            inc_query="clearance(g1, g2)",
            drill_part="g3",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="38_mm_planetary_set_5p",
            category="gear:planetary(5p)",
            scale_unit="mm",
            is_scene=True,
            view="top",
            code="""units("mm")
m = 2.0
zs = 14
zp = 14
r_orb = m * (zs + zp) / 2
sun = gear(zs, module=m, h=8, bore=4, z0=4) | mat("steel", color=(0.6,0.68,0.78), metallic=0.9, roughness=0.22)
p1 = gear(zp, module=m, h=8, bore=3, z0=4) | rot(0,0,180/zp) | move(r_orb, 0, 0)
p2 = gear(zp, module=m, h=8, bore=3, z0=4) | rot(0,0,180/zp) | move(r_orb*cos(2*pi/3), r_orb*sin(2*pi/3), 0)
p3 = gear(zp, module=m, h=8, bore=3, z0=4) | rot(0,0,180/zp) | move(r_orb*cos(4*pi/3), r_orb*sin(4*pi/3), 0)
carrier = cyl(r_orb + 16, 3.5, segs=36, z0=0) | cut(cyl(5, 8, segs=20, z0=-1))""",
            inc_edit="carrier = carrier | bevel(bottom_rim, 0.5, segs=1)",
            inc_query="clearance(sun, p1)",
            drill_part="sun",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="39_mm_vbelt_pulley",
            category="gear:pulley",
            scale_unit="mm",
            is_scene=False,
            view="right",
            code="""units("mm")
pulley = revolve([(34,0),(34,3),(22,9),(22,13),(34,19),(34,22),(12,22),(12,26)], segs=40)
  | cut(cyl(6, 32, segs=24, z0=-3))""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="40_mm_step_cone_pulley",
            category="gear:step_pulley",
            scale_unit="mm",
            is_scene=False,
            view="iso",
            code="""units("mm")
cone_p = revolve([(40,0),(40,10),(32,10),(32,20),(24,20),(24,30),(16,30),(16,40)], segs=36)
  | cut(cyl(6, 48, segs=24, z0=-4))
  | cut(box(3, 4, 48, at=(0, 6.5, 20)))""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
    ])

    # =========================================================================
    # 41-50: Enclosures, Shells & Industrial Design (mm / cm, 1-5 parts)
    # =========================================================================
    cases.extend([
        TestCase(
            id="41_mm_handheld_sensor_case",
            category="id:enclosure",
            scale_unit="mm",
            is_scene=False,
            view="iso",
            code="""units("mm")
case = box(72, 130, 22, z0=0) | bevel(vertical, 10, segs=3) | shell(2.5, open_top=true)
  | cut(box(14, 8, 8, at=(0, -65, 10)))
  | mat("slate", color=(0.24,0.28,0.34), metallic=0.3, roughness=0.45)""",
            extra_formats=("glb", "stl", "svg", "png", "3mf"),
        ),
        TestCase(
            id="42_mm_sbc_tray_5p",
            category="id:tray(5p)",
            scale_unit="mm",
            is_scene=True,
            view="iso",
            code="""units("mm")
tray = box(92, 64, 18, z0=0) | bevel(vertical, 4, segs=2) | shell(2.2, open_top=true)
  | cut(box(16, 8, 10, at=(-20, -32, 10)))
  | cut(box(16, 8, 10, at=(15, -32, 10)))
p1 = cyl(3.2, 6, segs=16, at=(-34,-22,5))
p2 = cyl(3.2, 6, segs=16, at=(34,-22,5))
p3 = cyl(3.2, 6, segs=16, at=(-34,22,5))
p4 = cyl(3.2, 6, segs=16, at=(34,22,5))""",
            inc_edit="tray = tray | cut(box(12, 8, 8, at=(46, 0, 10)))",
            inc_query="clearance(p1, p2)",
            drill_part="tray",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="43_cm_planter_pot",
            category="id:planter",
            scale_unit="cm",
            is_scene=False,
            view="front",
            code="""units("cm")
pot = cone(5.5, 7.5, 13.0, segs=32, z0=0) | shell(0.7, open_top=true) | cut(cyl(0.8, 3.0, segs=16, z0=-1))
  | mat("clay", color=(0.76,0.44,0.30), metallic=0.0, roughness=0.78)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="44_cm_espresso_cup_saucer_2p",
            category="id:tableware(2p)",
            scale_unit="cm",
            is_scene=True,
            view="iso",
            code="""units("cm")
saucer = revolve([(3.2,0),(3.2,0.3),(6.2,1.2),(5.8,1.3),(3.0,0.55),(0,0.55)], segs=36) | mat("porcelain", color=(0.95,0.94,0.92), metallic=0.0, roughness=0.2)
_body = cyl(2.6, 5.8, segs=32, z0=0.6) | shell(0.35, open_top=true)
_ear = arc_tube(center=(2.5, 0, 3.5), rx=1.4, rz=1.6, start=-80, end=80, r=0.35)
cup = _body | add(_ear) | mat("porcelain", color=(0.95,0.94,0.92), metallic=0.0, roughness=0.2)""",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="45_cm_desk_organizer_4p",
            category="id:organizer(4p)",
            scale_unit="cm",
            is_scene=True,
            view="iso",
            code="""units("cm")
shell_box = box(18, 9, 10, z0=0) | bevel(vertical, 1.0, segs=2) | shell(0.6, open_top=true)
div_l = box(0.4, 7.6, 8.8, at=(-3.0, 0, 5.1))
div_r = box(0.4, 7.6, 8.8, at=(3.0, 0, 5.1))
tray_f = box(18, 6, 3.5, at=(0, -8.0, 1.75)) | bevel(vertical, 0.8, segs=2) | shell(0.5, open_top=true)""",
            inc_edit="tray_f = tray_f | mat(\"walnut\", color=(0.45,0.30,0.18), metallic=0.0, roughness=0.6)",
            inc_query="clearance(shell_box, tray_f)",
            drill_part="tray_f",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="46_cm_table_lamp_3p",
            category="id:lamp(3p)",
            scale_unit="cm",
            is_scene=True,
            view="front",
            code="""units("cm")
base = cyl(8.5, 2.2, segs=36, z0=0) | bevel(top_rim, 0.4, segs=2) | mat("brass", color=(0.82,0.68,0.30), metallic=0.9, roughness=0.25)
stem = cyl(1.0, 28, segs=24) | on(base) | mat("brass", color=(0.82,0.68,0.30), metallic=0.9, roughness=0.25)
shade = cone(12.5, 7.0, 14.0, segs=36) | shell(0.35, open_top=true) | move(0, 0, 29) | mat("linen", color=(0.94,0.91,0.84), metallic=0.0, roughness=0.85)""",
            inc_edit="base = base | cut(cyl(0.6, 4, segs=16, axis=y, at=(0, -8, 1.1)))",
            inc_query="clearance(base, shade)",
            drill_part="shade",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="47_mm_audio_knob",
            category="id:knob",
            scale_unit="mm",
            is_scene=False,
            view="iso",
            code="""units("mm")
def ring(n, r, z=0) = [(r * cos(2 * pi * i / n), r * sin(2 * pi * i / n), z) for i in range(n)]
knob = cyl(14, 18, segs=36, z0=0) | bevel(top_rim, 1.8, segs=2)
  | cut(cyl(1.1, 14, segs=10), at=ring(12, 14.2, 8))
  | cut(cyl(3.2, 14, segs=20, z0=-1))""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="48_cm_picture_frame_2p",
            category="id:frame(2p)",
            scale_unit="cm",
            is_scene=True,
            view="front",
            code="""units("cm")
frame = extrude2d([(-12,-16),(12,-16),(12,16),(-12,16)], 0, 2.2, holes=[[(-9,-13),(9,-13),(9,13),(-9,13)]]) | mat("oak", color=(0.68,0.48,0.28), metallic=0.0, roughness=0.55)
backing = box(19, 27, 0.4, at=(0, 0, -0.25)) | mat("mdf", color=(0.55,0.45,0.34), metallic=0.0, roughness=0.8)""",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="49_mm_battery_holder",
            category="id:holder",
            scale_unit="mm",
            is_scene=False,
            view="top",
            code="""units("mm")
_shell = box(36, 62, 18, z0=0) | bevel(vertical, 3, segs=1) | shell(2.0, open_top=true)
_wall = box(2.0, 56, 15, at=(0, 0, 9.5))
holder = _shell | add(_wall)""",
            extra_formats=("glb", "stl", "svg", "png", "3mf"),
        ),
        TestCase(
            id="50_cm_smart_speaker_3p",
            category="id:speaker(3p)",
            scale_unit="cm",
            is_scene=True,
            view="iso",
            code="""units("cm")
foot = cyl(6.2, 0.8, segs=36, z0=0) | mat("rubber", color=(0.15,0.16,0.18), metallic=0.0, roughness=0.9)
body = cone(6.8, 5.8, 17.0, segs=40) | bevel(top_rim, 0.6, segs=2) | on(foot) | mat("fabric", color=(0.32,0.34,0.38), metallic=0.0, roughness=0.85)
ring_top = torus(4.6, 0.35) | move(0, 0, 17.9) | mat("accent", color=(0.20,0.68,0.92), metallic=0.2, roughness=0.3)""",
            inc_edit="foot = foot | bevel(bottom_rim, 0.2, segs=1)",
            inc_query="clearance(foot, ring_top)",
            drill_part="body",
            extra_formats=("glb", "svg", "png"),
        ),
    ])

    # =========================================================================
    # 51-60: Organic, Lofts, Revolves, Curves & Deformers (m / cm, 1-4 parts)
    # =========================================================================
    cases.extend([
        TestCase(
            id="51_m_chess_rook",
            category="organic:revolve+csg",
            scale_unit="m",
            is_scene=False,
            view="iso",
            code="""rook = revolve([(0.65,0),(0.65,0.2),(0.55,0.28),(0.38,0.45),(0.32,1.35),(0.48,1.52),(0.48,1.90),(0.30,1.90),(0.30,1.65),(0,1.65)], segs=32)
  | cut(box(1.2, 0.22, 0.35, at=(0, 0, 1.82)))
  | cut(box(0.22, 1.2, 0.35, at=(0, 0, 1.82)))""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="52_m_chess_bishop",
            category="organic:revolve+slot",
            scale_unit="m",
            is_scene=False,
            view="front",
            code="""bishop = revolve([(0.62,0),(0.62,0.18),(0.50,0.26),(0.26,0.75),(0.22,1.35),(0.36,1.45),(0.24,1.55),(0.36,1.88),(0.22,2.18),(0.10,2.30),(0.14,2.38),(0,2.46)], segs=32)
  | cut(box(0.8, 0.10, 0.45, rot=(0, 35, 0), at=(0.24, 0, 1.98)))""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="53_cm_hourglass_decanter",
            category="organic:subsurf",
            scale_unit="cm",
            is_scene=False,
            view="right",
            code="""units("cm")
decanter = revolve([(5.5,0),(5.8,3.0),(3.2,8.5),(2.4,12.0),(3.6,17.0),(3.2,21.0),(2.7,21.0),(3.0,17.0),(1.9,12.0),(2.6,8.5),(5.0,3.0),(4.8,0.8),(0,0.8)], segs=32)
  | subsurf(levels=1, crease=true)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="54_m_hex_to_square_nozzle",
            category="organic:loft",
            scale_unit="m",
            is_scene=False,
            view="iso",
            code="""def poly(r, n, a0=0) = [(r*cos(2*pi*i/n + a0), r*sin(2*pi*i/n + a0)) for i in range(n)]
nozzle = loft([(0.0, poly(1.2, 6)), (1.2, poly(0.95, 6, 0.25)), (2.4, poly(0.7, 6, 0.5))], segs=24)
  | shell(0.10, open_top=true)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="55_m_twisted_hex_tower",
            category="organic:loft_twist",
            scale_unit="m",
            is_scene=False,
            view="iso",
            code="""def hexp(r, a) = [(r*cos(2*pi*i/6 + a), r*sin(2*pi*i/6 + a)) for i in range(6)]
tower = loft([(0, hexp(1.4, 0.0)), (1.5, hexp(1.25, 0.26)), (3.0, hexp(1.1, 0.52)), (4.5, hexp(0.95, 0.78)), (6.0, hexp(0.8, 1.04))], segs=24)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="56_m_bezier_exhaust_3p",
            category="curve:bezier(3p)",
            scale_unit="m",
            is_scene=True,
            view="iso",
            code="""p_rail = bezier([(0,0,0),(0,0,1.0),(1.2,0.5,1.6),(2.2,0.5,1.6)], segs=24)
pipe_main = tube(p_rail, r=0.18) | mat("titanium", color=(0.70,0.72,0.76), metallic=0.92, roughness=0.24)
flange_in = cyl(0.32, 0.08, segs=24, z0=-0.04)
flange_out = cyl(0.32, 0.08, segs=24, axis=x, at=(2.2, 0.5, 1.6))""",
            inc_edit="flange_in = flange_in | bevel(top_rim, 0.02, segs=1)",
            inc_query="clearance(flange_in, flange_out)",
            drill_part="pipe_main",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="57_m_nurbs_coil_pipe",
            category="curve:nurbs",
            scale_unit="m",
            is_scene=False,
            view="iso",
            code="""pts = [(cos(i*0.9), sin(i*0.9), i*0.28) for i in range(10)]
path = nurbs(pts, degree=3, segs=40)
coil = tube(path, r=0.11)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="58_m_tapered_twisted_sweep",
            category="curve:sweep",
            scale_unit="m",
            is_scene=False,
            view="left",
            code="""rail = bezier([(0,0,0),(0.4,0.2,1.2),(-0.3,0.6,2.4),(0.2,1.0,3.6)], segs=28)
prof = [(-0.25,-0.08),(0.25,-0.08),(0.25,0.08),(-0.25,0.08)]
fin = sweep(prof, rail, scale_end=0.35, twist=75)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="59_m_deform_sculpture_4p",
            category="deform:4-part",
            scale_unit="m",
            is_scene=True,
            view="iso",
            code="""plinth = box(4.4, 1.8, 0.3, z0=0) | bevel(top_rim, 0.05, segs=1)
rib_a = box(0.4, 0.2, 2.2, z0=0.3) | deform("bend", axis=z, angle=45, subdivs=8) | move(-1.3, 0, 0)
rib_b = box(0.5, 0.5, 2.2, z0=0.3) | deform("twist", axis=z, angle=110, subdivs=10)
rib_c = cyl(0.35, 2.2, segs=20, z0=0.3) | deform("taper", axis=z, factor=0.4, subdivs=8) | move(1.3, 0, 0)""",
            inc_edit="plinth = plinth | mat(\"marble\", color=(0.90,0.89,0.86), metallic=0.0, roughness=0.3)",
            inc_query="clearance(rib_a, rib_c)",
            drill_part="rib_b",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="60_m_lattice_cushion",
            category="deform:lattice",
            scale_unit="m",
            is_scene=False,
            view="iso",
            code="""cushion = box(2.0, 2.0, 1.0) | subsurf(levels=1)
  | deform("lattice", corners=[(-1.1,-1.1,-0.5),(1.1,-1.1,-0.5),(-1.1,1.1,-0.5),(1.1,1.1,-0.5),(-0.8,-0.8,0.65),(0.8,-0.8,0.65),(-0.8,0.8,0.65),(0.8,0.8,0.65)])
  | smooth(angle=45)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
    ])

    # =========================================================================
    # 61-70: Architectural, Furniture & Structural Assemblies (m / ft, 7-30 parts)
    # =========================================================================
    pergola_lines = [
        'units("ft")',
        "post_1 = box(0.5, 0.5, 9, at=(-5, -4, 4.5))",
        "post_2 = box(0.5, 0.5, 9, at=(5, -4, 4.5))",
        "post_3 = box(0.5, 0.5, 9, at=(-5, 4, 4.5))",
        "post_4 = box(0.5, 0.5, 9, at=(5, 4, 4.5))",
        "beam_f = box(12, 0.4, 0.8, at=(0, -4, 9.4))",
        "beam_b = box(12, 0.4, 0.8, at=(0, 4, 9.4))",
    ] + [f"rafter_{i} = box(0.3, 10, 0.6, at=({-4.8 + i*2.4:.1f}, 0, 10.1))" for i in range(5)]

    bookshelf_lines = [
        'units("m")',
        "side_l = box(0.03, 0.34, 1.80, at=(-0.45, 0, 0.90))",
        "side_r = box(0.03, 0.34, 1.80, at=(0.45, 0, 0.90))",
        "back = box(0.93, 0.015, 1.80, at=(0, 0.178, 0.90))",
    ] + [f"shelf_{i} = box(0.87, 0.32, 0.028, at=(0, 0, {0.06 + i*0.42:.2f}))" for i in range(5)]

    dining_lines = [
        'units("m")',
        "leg_1 = cyl(0.035, 0.72, segs=16, at=(-0.75, -0.40, 0.36))",
        "leg_2 = cyl(0.035, 0.72, segs=16, at=(0.75, -0.40, 0.36))",
        "leg_3 = cyl(0.035, 0.72, segs=16, at=(-0.75, 0.40, 0.36))",
        "leg_4 = cyl(0.035, 0.72, segs=16, at=(0.75, 0.40, 0.36))",
        "tabletop = box(1.80, 1.00, 0.05) | bevel(top_rim, 0.01, segs=1) | on(leg_1)",
        "stool_1 = cyl(0.18, 0.46, segs=20, at=(-0.45, -0.78, 0.23))",
        "stool_2 = cyl(0.18, 0.46, segs=20, at=(0.45, -0.78, 0.23))",
        "stool_3 = cyl(0.18, 0.46, segs=20, at=(-0.45, 0.78, 0.23))",
        "stool_4 = cyl(0.18, 0.46, segs=20, at=(0.45, 0.78, 0.23))",
    ]

    stair_lines = [
        'units("m")',
        "str_l = box(0.08, 3.2, 0.25, at=(-0.55, 1.5, 1.0))",
        "str_r = box(0.08, 3.2, 0.25, at=(0.55, 1.5, 1.0))",
    ] + [f"tread_{i} = box(1.02, 0.28, 0.045, at=(0, {i*0.30:.2f}, {0.18 + i*0.18:.2f}))" for i in range(10)]

    piperack_lines = [
        'units("m")',
    ] + [f"post_{i} = box(0.18, 0.18, 4.0, at=({-6 + (i%3)*6}, {-1.8 if i<3 else 1.8}, 2.0))" for i in range(6)] \
      + [f"cross_{i} = box(0.14, 3.8, 0.16, at=({-6 + (i%3)*6}, 0, {2.5 if i<3 else 3.8}))" for i in range(6)] \
      + [f"pipe_{i} = cyl(0.16, 14.0, segs=20, axis=x, at=(0, {-0.8 + i*0.8:.1f}, 2.75))" for i in range(3)]

    aqueduct_lines = [
        'units("m")',
        "deck = box(18, 2.2, 0.9, at=(0, 0, 4.45)) | cut(box(18.4, 1.2, 0.6, at=(0, 0, 4.75)))",
    ] + [f"arch_{i} = box(5.4, 2.0, 4.0, at=({-6 + i*6}, 0, 2.0)) | cut(cyl(1.8, 2.6, segs=24, axis=y, at=({-6 + i*6}, 0, 1.8)))" for i in range(3)] \
      + [f"pier_{i} = box(0.9, 2.2, 4.0, at=({-9 + i*6}, 0, 2.0))" for i in range(4)]

    kiosk_lines = [
        'units("m")',
        "floor = cyl(3.4, 0.3, segs=8, z0=0)",
        "roof = cone(3.8, 0.2, 1.8, segs=8, z0=3.3)",
    ] + [f"col_{i} = cyl(0.14, 3.0, segs=12, at=({2.8*np.cos(2*np.pi*i/8):.3f}, {2.8*np.sin(2*np.pi*i/8):.3f}, 1.8))" for i in range(8)]

    server_rack_lines = [
        'units("m")',
        "frame_l = box(0.05, 0.90, 2.0, at=(-0.30, 0, 1.0))",
        "frame_r = box(0.05, 0.90, 2.0, at=(0.30, 0, 1.0))",
        "frame_t = box(0.65, 0.90, 0.05, at=(0, 0, 2.025))",
        "frame_b = box(0.65, 0.90, 0.05, at=(0, 0, 0.025))",
    ] + [f"srv_{i} = box(0.52, 0.78, 0.085, at=(0, 0, {0.20 + i*0.24:.2f})) | bevel(vertical, 0.008, segs=1)" for i in range(7)]

    solar_lines = [
        'units("m")',
        "rail_0 = box(10, 0.12, 0.12, at=(0, -1.8, 0.6))",
        "rail_1 = box(10, 0.12, 0.12, at=(0, 0.0, 0.6))",
        "rail_2 = box(10, 0.12, 0.12, at=(0, 1.8, 0.6))",
        "rail_3 = box(10, 0.12, 0.12, at=(0, 3.6, 0.6))",
    ] + [f"pan_{r}_{c} = box(1.9, 1.1, 0.05, rot=(22, 0, 0), at=({-3.3 + c*2.2:.1f}, {-1.8 + r*1.8:.1f}, 0.95))" for r in range(3) for c in range(4)]

    bay_30_lines = [
        f"b_{r}_{c} = box(0.8, 0.8, 2.4, at=({c*2.0:.1f}, {r*2.0:.1f}, 1.2))"
        for r in range(5)
        for c in range(6)
    ]

    cases.extend([
        TestCase("61_ft_timber_pergola_11p", "arch:ft(11p)", "ft", True, "iso", "\n".join(pergola_lines),
                 inc_edit="beam_f = beam_f | bevel(top_rim, 0.08, segs=1)", inc_query="clearance(post_1, beam_f)", drill_part="rafter_2", extra_formats=("glb", "svg", "png")),
        TestCase("62_m_bookshelf_8p", "arch:furniture(8p)", "m", True, "front", "\n".join(bookshelf_lines),
                 inc_edit="shelf_2 = shelf_2 | bevel(top_rim, 0.005, segs=1)", inc_query="clearance(shelf_1, shelf_2)", drill_part="shelf_2", extra_formats=("glb", "svg", "png")),
        TestCase("63_m_dining_set_9p", "arch:furniture(9p)", "m", True, "iso", "\n".join(dining_lines),
                 inc_edit="stool_1 = stool_1 | bevel(top_rim, 0.02, segs=1)", inc_query="clearance(stool_1, tabletop)", drill_part="tabletop", extra_formats=("glb", "svg", "png")),
        TestCase("64_m_stair_flight_12p", "arch:stairs(12p)", "m", True, "right", "\n".join(stair_lines),
                 inc_edit="tread_5 = tread_5 | bevel(top_rim, 0.008, segs=1)", inc_query="clearance(tread_0, tread_9)", drill_part="tread_5", extra_formats=("glb", "svg", "png")),
        TestCase("65_m_pipe_rack_15p", "arch:industrial(15p)", "m", True, "iso", "\n".join(piperack_lines),
                 inc_edit="pipe_1 = pipe_1 | mat(\"yellow\", color=(0.92,0.75,0.12), metallic=0.4, roughness=0.4)", inc_query="clearance(pipe_0, pipe_2)", drill_part="pipe_1", extra_formats=("glb", "svg", "png")),
        TestCase("66_m_stone_aqueduct_8p", "arch:bridge(8p)", "m", True, "front", "\n".join(aqueduct_lines),
                 inc_edit="deck = deck | bevel(top_rim, 0.05, segs=1)", inc_query="clearance(pier_0, pier_3)", drill_part="deck", extra_formats=("glb", "svg", "png")),
        TestCase("67_m_octagonal_kiosk_10p", "arch:kiosk(10p)", "m", True, "iso", "\n".join(kiosk_lines),
                 inc_edit="floor = floor | bevel(top_rim, 0.04, segs=1)", inc_query="clearance(floor, roof)", drill_part="roof", extra_formats=("glb", "svg", "png")),
        TestCase("68_m_server_rack_11p", "arch:datacenter(11p)", "m", True, "iso", "\n".join(server_rack_lines),
                 inc_edit="srv_3 = srv_3 | cut(box(0.08, 0.10, 0.03, at=(0, -0.39, 0.92)))", inc_query="clearance(srv_2, srv_3)", drill_part="srv_3", extra_formats=("glb", "svg", "png")),
        TestCase("69_m_solar_array_16p", "arch:solar(16p)", "m", True, "iso", "\n".join(solar_lines),
                 inc_edit="pan_1_2 = pan_1_2 | mat(\"pv\", color=(0.10,0.16,0.38), metallic=0.6, roughness=0.2)", inc_query="clearance(pan_0_0, pan_2_3)", drill_part="pan_1_2", extra_formats=("glb", "svg", "png")),
        TestCase("70_m_warehouse_bay_30p", "arch:large(30p)", "m", True, "iso", "\n".join(bay_30_lines),
                 inc_edit="b_2_3 = b_2_3 | bevel(vertical, 0.08, segs=1)", inc_query="clearance(b_0_0, b_4_5)", drill_part="b_2_3", extra_formats=("glb", "svg", "png")),
    ])

    # =========================================================================
    # 71-80: Micro (um), Heavy CSG, 2D Sketches & Patterns (1-4 parts)
    # =========================================================================
    cases.extend([
        TestCase(
            id="71_um_mems_comb_frame",
            category="scale:micro(um)",
            scale_unit="um",
            is_scene=False,
            view="top",
            code="""units("um")
mems = extrude2d([(-250,-180),(250,-180),(250,180),(-250,180)], 0, 45,
  holes=[[(-180,-110),(-40,-110),(-40,110),(-180,110)],[(40,-110),(180,-110),(180,110),(40,110)]])""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="72_um_optical_ring",
            category="scale:micro(um)",
            scale_unit="um",
            is_scene=False,
            view="top",
            code="""units("um")
ring = pipe(600, 420, 180, z0=0)
  | cut(box(120, 1400, 90, at=(0, 0, 150)))
  | cut(box(1400, 120, 90, at=(0, 0, 150)))""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="73_um_sensor_pkg_3p",
            category="scale:micro(3p)",
            scale_unit="um",
            is_scene=True,
            view="iso",
            code="""units("um")
sub = box(600, 600, 120, z0=0)
die = box(320, 320, 90, z0=120.5)
cap = box(580, 580, 160, z0=121) | shell(45, open_top=false)""",
            inc_edit="sub = sub | bevel(vertical, 30, segs=1)",
            inc_query="clearance(sub, die)",
            drill_part="die",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="74_mm_24hole_bolt_ring",
            category="csg:24-hole",
            scale_unit="mm",
            is_scene=False,
            view="top",
            code="""units("mm")
def ring(n, r, z=0) = [(r * cos(2 * pi * i / n), r * sin(2 * pi * i / n), z) for i in range(n)]
flange = cyl(120, 14, segs=48, z0=0)
  | cut(cyl(70, 24, segs=36, at=(0, 0, 7)))
  | cut(cyl(4.5, 24, segs=14), at=ring(24, 96, 7))""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="75_mm_heatsink_8fins",
            category="pattern:linear",
            scale_unit="mm",
            is_scene=False,
            view="iso",
            code="""units("mm")
_base = box(80, 60, 8, z0=0)
_fins = box(4, 60, 24, at=(-35, 0, 19)) | array(8, step=(10, 0, 0))
sink = _base | add(_fins)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="76_mm_perforated_baffle_16h",
            category="csg:grid(16h)",
            scale_unit="mm",
            is_scene=False,
            view="top",
            code="""units("mm")
def row(y) = [(-36 + 24*i, y, 5) for i in range(4)]
_h = cyl(5.5, 18, segs=14)
baffle = box(110, 110, 10, z0=0) | bevel(vertical, 6, segs=2)
  | cut(_h, at=row(-36)) | cut(_h, at=row(-12)) | cut(_h, at=row(12)) | cut(_h, at=row(36))""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="77_mm_gusset_extrude2d",
            category="sketch:extrude2d",
            scale_unit="mm",
            is_scene=False,
            view="top",
            code="""units("mm")
def circ(cx, cy, r) = [(cx + r*cos(2*pi*i/14), cy + r*sin(2*pi*i/14)) for i in range(14)]
gusset = extrude2d([(0,0),(100,0),(100,20),(20,100),(0,100)], 0, 8,
  holes=[circ(20, 20, 7), circ(55, 15, 6), circ(15, 55, 6), circ(36, 36, 10)])""",
            extra_formats=("glb", "stl", "svg", "png", "3mf"),
        ),
        TestCase(
            id="78_mm_star_cam_plate",
            category="sketch:star",
            scale_unit="mm",
            is_scene=False,
            view="top",
            code="""units("mm")
pts = [((35 + 6*cos(6*2*pi*i/24))*cos(2*pi*i/24), (35 + 6*cos(6*2*pi*i/24))*sin(2*pi*i/24)) for i in range(24)]
hole = [(10*cos(2*pi*i/16), 10*sin(2*pi*i/16)) for i in range(16)]
cam = extrude2d(pts, 0, 6, holes=[hole]) | bevel(top_rim, 0.8, segs=1)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="79_mm_mirrored_clevis",
            category="pattern:mirror",
            scale_unit="mm",
            is_scene=False,
            view="iso",
            code="""units("mm")
lug = box(14, 26, 32, at=(18, 0, 16)) | bevel(top_rim, 2, segs=1) | cut(cyl(5, 24, segs=20, axis=x, at=(18, 0, 22)))
base = box(50, 26, 8, z0=0)
clevis = base | add(lug) | add(lug | mirror(x))""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="80_mm_radial_6lobe_manifold",
            category="pattern:radial",
            scale_unit="mm",
            is_scene=False,
            view="top",
            code="""units("mm")
_core = cyl(20, 16.4, segs=28, z0=-0.2)
_lobes = cyl(9.5, 15.6, segs=18, z0=0.2) | radial(6, r=20, axis=z)
mani = _core | add(_lobes) | cut(cyl(11, 24, segs=24, z0=-4))""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
    ])

    # =========================================================================
    # 81-90: Remesh, Bisect, Text3D, UV, Decimate & 7-Format Exports (1-4 parts)
    # =========================================================================
    cases.extend([
        TestCase(
            id="81_m_remesh_metaball_cluster",
            category="ops:remesh",
            scale_unit="m",
            is_scene=False,
            view="iso",
            code="""blob = sphere(1.0) | add(sphere(0.85, at=(1.1, 0.3, 0.2))) | add(sphere(0.75, at=(-0.9, -0.4, 0.4))) | remesh(voxel_size=0.12)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="82_m_bisect_half_dome",
            category="ops:bisect",
            scale_unit="m",
            is_scene=False,
            view="front",
            code="""dome = sphere(1.4) | shell(0.18, open_top=false) | bisect(normal=(0, 0, 1), offset=0.0, clear_inner=false)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="83_m_quarter_cutaway_shaft",
            category="ops:dual_bisect",
            scale_unit="m",
            is_scene=False,
            view="iso",
            code="""shaft = revolve([(0.9,0),(0.9,0.5),(0.5,0.5),(0.5,1.8),(0.75,1.8),(0.75,2.4),(0.35,2.4),(0.35,3.2),(0,3.2)], segs=32)
  | bisect(normal=(1, 0, 0), offset=0.0)
  | bisect(normal=(0, 1, 0), offset=0.0)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="84_mm_serial_tag_text3d",
            category="ops:text3d",
            scale_unit="mm",
            is_scene=False,
            view="top",
            code="""units("mm")
_tag = box(72, 24, 4, z0=0) | bevel(vertical, 3, segs=2) | cut(cyl(2.5, 10, segs=16, at=(-29, 0, 2)))
_txt = text3d("SN-042", height=9, depth=2.5) | align_z0(3.6) | move(3, 0, 0)
tag = _tag | add(_txt)""",
            extra_formats=("glb", "stl", "3mf", "svg", "png"),
        ),
        TestCase(
            id="85_mm_lab_sign_2p",
            category="ops:text3d(2p)",
            scale_unit="mm",
            is_scene=True,
            view="front",
            code="""units("mm")
plate = box(100, 32, 6, z0=0) | bevel(vertical, 4, segs=2) | mat("navy", color=(0.12,0.22,0.42), metallic=0.4, roughness=0.4)
letters = text3d("LAB 09", height=14, depth=3) | align_z0(6.05) | mat("gold", color=(0.90,0.74,0.26), metallic=0.92, roughness=0.2)""",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="86_m_torus_decimate_unwrap",
            category="ops:uv+decimate",
            scale_unit="m",
            is_scene=False,
            view="iso",
            code="""ring = torus(1.4, 0.45) | subsurf(levels=2) | decimate(faces=420) | unwrap(angle=45, margin=0.01) | smooth(angle=40)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="87_m_goblet_decimate_smooth",
            category="ops:decimate",
            scale_unit="m",
            is_scene=False,
            view="right",
            code="""cup = revolve([(0.6,0),(0.6,0.15),(0.2,0.25),(0.16,0.75),(0.65,1.3),(0.65,1.7),(0.55,1.7),(0.50,1.25),(0.14,0.85),(0,0.82)], segs=36)
  | subsurf(levels=1, crease=true) | decimate(ratio=0.45) | smooth(angle=35)""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
        TestCase(
            id="88_m_uv_prop_set_4p",
            category="ops:uv_scene(4p)",
            scale_unit="m",
            is_scene=True,
            view="iso",
            code="""a = box(1.2, 1.2, 1.2, at=(-2.5, 0, 0.6)) | bevel(all, 0.12, segs=1) | unwrap(angle=45) | mat("red", color=(0.82,0.22,0.20), metallic=0.2, roughness=0.4)
b = cyl(0.6, 1.4, segs=24, at=(-0.8, 0, 0.7)) | unwrap(angle=45) | mat("green", color=(0.20,0.72,0.34), metallic=0.2, roughness=0.4)
c = cone(0.65, 0.2, 1.4, segs=24, at=(0.9, 0, 0.7)) | unwrap(angle=45) | mat("blue", color=(0.22,0.44,0.86), metallic=0.2, roughness=0.4)
d = torus(0.55, 0.2, at=(2.6, 0, 0.6)) | unwrap(angle=45) | mat("gold", color=(0.86,0.70,0.24), metallic=0.85, roughness=0.25)""",
            inc_edit="a = a | move(0, 0.3, 0)",
            inc_query="clearance(a, b)",
            drill_part="d",
            extra_formats=("glb", "svg", "png"),
        ),
        TestCase(
            id="89_mm_all_7_formats_fused",
            category="export:7-formats",
            scale_unit="mm",
            is_scene=False,
            view="quad",
            code="""units("mm")
part = box(50, 36, 14, z0=0) | bevel(vertical, 4, segs=2) | cut(cyl(7, 24, segs=24, at=(0,0,7))) | cut(cyl(3, 24, segs=16), at=[(-18,-10,7),(18,-10,7),(-18,10,7),(18,10,7)])""",
            extra_formats=("glb", "stl", "3mf", "step", "obj", "svg", "png"),
        ),
        TestCase(
            id="90_m_multi_view_check",
            category="render:views",
            scale_unit="m",
            is_scene=False,
            view="back",
            code="""arch = box(4.0, 1.4, 2.0, z0=0) | bevel(top_rim, 0.15, segs=2) | cut(cyl(1.1, 2.4, segs=28, axis=y))""",
            extra_formats=("glb", "stl", "svg", "png"),
        ),
    ])

    # =========================================================================
    # 91-100: Complex Multi-Part Scenes & Stateful Iterative Workflows (6-20 parts)
    # =========================================================================
    drone_code = """units("mm")
body = box(70, 70, 16, z0=0) | bevel(vertical, 10, segs=2)
top_deck = box(60, 60, 4, z0=22) | bevel(vertical, 8, segs=2)
arm_1 = box(75, 12, 8, rot=(0, 0, 45), at=(52, 52, 8))
arm_2 = box(75, 12, 8, rot=(0, 0, -45), at=(52, -52, 8))
arm_3 = box(75, 12, 8, rot=(0, 0, -45), at=(-52, 52, 8))
arm_4 = box(75, 12, 8, rot=(0, 0, 45), at=(-52, -52, 8))"""

    cnc_code = """units("mm")
bed = box(360, 280, 24, z0=0)
rail_l = cyl(8, 340, segs=16, axis=x, at=(0, -110, 32))
rail_r = cyl(8, 340, segs=16, axis=x, at=(0, 110, 32))
up_l = box(32, 24, 180, at=(-20, -125, 114))
up_r = box(32, 24, 180, at=(-20, 125, 114))
bridge = box(36, 274, 42, at=(-20, 0, 184))
carriage = box(48, 56, 62, at=(14, 0, 184))
spindle = cyl(24, 110, segs=24, at=(28, 0, 150))"""

    speaker_sys_code = """units("cm")
amp = box(26, 22, 8, z0=0) | bevel(vertical, 1, segs=1)
knob_l = cyl(1.8, 2.0, segs=20, axis=y, at=(-8, -11.8, 4))
knob_r = cyl(1.8, 2.0, segs=20, axis=y, at=(8, -11.8, 4))
spk_l = box(16, 20, 28, at=(-26, 0, 14)) | bevel(vertical, 1.2, segs=1)
spk_r = box(16, 20, 28, at=(26, 0, 14)) | bevel(vertical, 1.2, segs=1)
drv_l = cyl(5.2, 1.2, segs=24, axis=y, at=(-26, -10.4, 11))
drv_r = cyl(5.2, 1.2, segs=24, axis=y, at=(26, -10.4, 11))"""

    lab_bench_12 = "\n".join([
        'units("m")',
        "bench_top = box(2.4, 0.9, 0.06, at=(0, 0, 0.88))",
        "leg_0 = box(0.07, 0.07, 0.85, at=(-1.1, -0.38, 0.425))",
        "leg_1 = box(0.07, 0.07, 0.85, at=(1.1, -0.38, 0.425))",
        "leg_2 = box(0.07, 0.07, 0.85, at=(-1.1, 0.38, 0.425))",
        "leg_3 = box(0.07, 0.07, 0.85, at=(1.1, 0.38, 0.425))",
        "riser_l = box(0.05, 0.05, 0.65, at=(-1.1, 0.38, 1.23))",
        "riser_r = box(0.05, 0.05, 0.65, at=(1.1, 0.38, 1.23))",
        "upper_shelf = box(2.3, 0.35, 0.04, at=(0, 0.25, 1.56))",
        "scope = box(0.38, 0.22, 0.24, at=(-0.65, 0.22, 1.70)) | bevel(vertical, 0.02, segs=1)",
        "psu = box(0.32, 0.26, 0.18, at=(0.0, 0.22, 1.67)) | bevel(vertical, 0.02, segs=1)",
        "dmm = box(0.28, 0.24, 0.14, at=(0.65, 0.22, 1.65)) | bevel(vertical, 0.02, segs=1)",
        "mat_esd = box(1.2, 0.6, 0.008, at=(0, -0.1, 0.915))",
    ])

    conveyor_14 = "\n".join([
        'units("m")',
        "rail_l = box(3.2, 0.06, 0.14, at=(0, -0.38, 0.82))",
        "rail_r = box(3.2, 0.06, 0.14, at=(0, 0.38, 0.82))",
        "leg_0 = box(0.06, 0.06, 0.78, at=(-1.4, -0.38, 0.39))",
        "leg_1 = box(0.06, 0.06, 0.78, at=(1.4, -0.38, 0.39))",
        "leg_2 = box(0.06, 0.06, 0.78, at=(-1.4, 0.38, 0.39))",
        "leg_3 = box(0.06, 0.06, 0.78, at=(1.4, 0.38, 0.39))",
    ] + [f"roller_{i} = cyl(0.045, 0.68, segs=16, axis=y, at=({-1.4 + i*0.4:.1f}, 0, 0.84))" for i in range(8)])

    battery_pack_17 = "\n".join([
        'units("mm")',
        "housing = box(106, 106, 72, z0=0) | bevel(vertical, 4, segs=1) | shell(3, open_top=true)",
    ] + [f"cell_{r}_{c} = cyl(9.0, 65.0, segs=16, at=({-33 + c*22}, {-33 + r*22}, 36))" for r in range(4) for c in range(4)])

    truss_20 = "\n".join([
        'units("m")',
        "deck = box(20, 4.0, 0.35, at=(0, 0, 3.2))",
        "chord_l = box(20, 0.25, 0.25, at=(0, -1.9, 5.4))",
        "chord_r = box(20, 0.25, 0.25, at=(0, 1.9, 5.4))",
        "pier_l = box(1.2, 4.2, 3.0, at=(-9.4, 0, 1.5))",
        "pier_r = box(1.2, 4.2, 3.0, at=(9.4, 0, 1.5))",
    ] + [f"vpost_l{i} = box(0.22, 0.22, 2.0, at=({-8 + i*4}, -1.9, 4.3))" for i in range(5)] \
      + [f"vpost_r{i} = box(0.22, 0.22, 2.0, at=({-8 + i*4}, 1.9, 4.3))" for i in range(5)] \
      + [f"xbeam_{i} = box(0.22, 3.8, 0.22, at=({-8 + i*4}, 0, 5.4))" for i in range(5)])

    watcher_5p_code = """units("mm")
base = box(80, 60, 10, z0=0) | bevel(vertical, 4, segs=2)
post_a = cyl(6, 28, segs=20, at=(-26, -18, 24))
post_b = cyl(6, 28, segs=20, at=(26, -18, 24))
post_c = cyl(6, 28, segs=20, at=(-26, 18, 24))
post_d = cyl(6, 28, segs=20, at=(26, 18, 24))"""

    multi_edit_6p = """units("mm")
m0 = box(20, 20, 20, at=(0, 0, 10))
m1 = box(20, 20, 20, at=(30, 0, 10))
m2 = box(20, 20, 20, at=(60, 0, 10))
m3 = cyl(10, 20, segs=20, at=(0, 30, 10))
m4 = cyl(10, 20, segs=20, at=(30, 30, 10))
m5 = cyl(10, 20, segs=20, at=(60, 30, 10))"""

    flagship_12p = """units("mm")
m = 2.0
cd = m * (12 + 24) / 2
housing = box(110, 76, 28, at=(18, 0, 14)) | bevel(vertical, 6, segs=2) | shell(4, open_top=true) | mat("teal", color=(0.16,0.52,0.58), metallic=0.6, roughness=0.35)
lid = box(110, 76, 5, at=(18, 0, 31)) | bevel(vertical, 6, segs=2) | cut(cyl(5, 12, segs=20, at=(0,0,31))) | mat("smoke", color=(0.24,0.26,0.30), metallic=0.3, roughness=0.45)
pinion = gear(12, module=m, h=10, bore=4, z0=6) | mat("steel", color=(0.64,0.70,0.78), metallic=0.9, roughness=0.24)
wheel = gear(24, module=m, h=10, bore=5, z0=6) | rot(0,0,180/24) | move(cd, 0, 0) | mat("brass", color=(0.82,0.66,0.28), metallic=0.88, roughness=0.28)
shaft_1 = cyl(3.8, 32, segs=20, z0=4)
shaft_2 = cyl(4.8, 22, segs=20, at=(cd, 0, 15))
so_1 = cyl(4, 18, segs=16, at=(-28, -28, 13))
so_2 = cyl(4, 18, segs=16, at=(64, -28, 13))
so_3 = cyl(4, 18, segs=16, at=(-28, 28, 13))
so_4 = cyl(4, 18, segs=16, at=(64, 28, 13))
foot_l = box(18, 76, 6, at=(-28, 0, -3))
foot_r = box(18, 76, 6, at=(64, 0, -3))"""

    cases.extend([
        TestCase("91_mm_drone_frame_6p", "scene:drone(6p)", "mm", True, "iso", drone_code,
                 inc_edit="top_deck = top_deck | cut(cyl(8, 10, segs=20, at=(0,0,22)))", inc_query="clearance(body, top_deck)", drill_part="top_deck", extra_formats=("glb", "svg", "png")),
        TestCase("92_mm_cnc_gantry_8p", "scene:cnc(8p)", "mm", True, "iso", cnc_code,
                 inc_edit="carriage = carriage | bevel(vertical, 3, segs=1)", inc_query="clearance(bed, spindle)", drill_part="spindle", extra_formats=("glb", "svg", "png")),
        TestCase("93_cm_hifi_system_7p", "scene:hifi(7p)", "cm", True, "front", speaker_sys_code,
                 inc_edit="amp = amp | bevel(top_rim, 0.3, segs=1)", inc_query="clearance(spk_l, amp)", drill_part="amp", extra_formats=("glb", "svg", "png")),
        TestCase("94_m_lab_bench_12p", "scene:lab(12p)", "m", True, "iso", lab_bench_12,
                 inc_edit="scope = scope | mat(\"blue\", color=(0.18,0.42,0.78), metallic=0.3, roughness=0.4)", inc_query="clearance(bench_top, upper_shelf)", drill_part="scope", extra_formats=("glb", "svg", "png")),
        TestCase("95_m_conveyor_14p", "scene:conveyor(14p)", "m", True, "iso", conveyor_14,
                 inc_edit="roller_3 = roller_3 | mat(\"orange\", color=(0.90,0.44,0.14), metallic=0.2, roughness=0.5)", inc_query="clearance(roller_0, roller_7)", drill_part="roller_3", extra_formats=("glb", "svg", "png")),
        TestCase("96_mm_battery_pack_17p", "scene:battery(17p)", "mm", True, "iso", battery_pack_17,
                 inc_edit="cell_1_2 = cell_1_2 | mat(\"green\", color=(0.20,0.74,0.34), metallic=0.6, roughness=0.3)", inc_query="clearance(cell_0_0, cell_0_1)", drill_part="cell_1_2", extra_formats=("glb", "svg", "png")),
        TestCase("97_m_bridge_truss_20p", "scene:truss(20p)", "m", True, "iso", truss_20,
                 inc_edit="deck = deck | bevel(top_rim, 0.04, segs=1)", inc_query="clearance(deck, chord_l)", drill_part="deck", extra_formats=("glb", "svg", "png")),
        TestCase("98_mm_watcher_rollback_5p", "scene:watcher(5p)", "mm", True, "iso", watcher_5p_code,
                 inc_edit="post_b = post_b | bevel(top_rim, 1.0, segs=1)", inc_query="clearance(post_a, post_b)", drill_part="post_b", extra_formats=("glb", "svg", "png")),
        TestCase("99_mm_multi_edit_6p", "scene:multi_edit(6p)", "mm", True, "iso", multi_edit_6p,
                 inc_edit="m2 = m2 | bevel(vertical, 2.0, segs=1)\nm4 = m4 | cut(cyl(3, 28, segs=16, at=(30,30,10)))", inc_query="clearance(m0, m5)", drill_part="m4", extra_formats=("glb", "svg", "png")),
        TestCase("100_mm_flagship_gearbox_12p", "scene:flagship(12p)", "mm", True, "iso", flagship_12p,
                 inc_edit="lid = lid | cut(cyl(2.5, 12, segs=16), at=[(-28,-28,31),(64,-28,31),(-28,28,31),(64,28,31)])", inc_query="clearance(pinion, wheel)", drill_part="wheel", extra_formats=("glb", "svg", "png")),
    ])

    return cases


def main() -> None:
    all_cases = build_base_20() + build_extra_80()
    assert len(all_cases) == 100, f"expected 100 cases, got {len(all_cases)}"
    assert len({c.id for c in all_cases}) == 100, "duplicate case IDs"

    results: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    t_start = time.perf_counter()
    print(f"Running 100 diverse 3D model/scale/type/scene tests (Native + WASM + Main + trimesh)...\n", flush=True)

    for idx, tc in enumerate(all_cases, start=1):
        try:
            with tempfile.TemporaryDirectory() as td:
                td = Path(td)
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

                # Extra stateful rollback test on case 98
                if tc.id == "98_mm_watcher_rollback_5p":
                    after_calls.append(("tx", {"action": "checkpoint", "tag": "good"}))
                    after_calls.append(("eval", {"code": "base = box(5, 5, 5)", "strict": True}))
                    after_calls.append(("tx", {"action": "rollback", "tag": "good"}))
                    after_calls.append(("export", {"paths": [str(td / "rb.glb"), str(td / "rb.png")], "scene": True, "size": 128, "view": "iso"}))

                log_path = td / f"{tc.id}.jsonl"
                res_after, ms_after = run_mcp([str(NATIVE_AFTER)], after_calls, log_path=log_path)
                for r in res_after:
                    assert not r["result"].get("isError", False), f"native after error: {r}"

                wasm_paths = [str(td / f"wasm.{ext}") for ext in tc.extra_formats]
                wasm_calls = list(after_calls)
                wasm_calls[0] = ("eval", {**after_calls[0][1], "out": wasm_paths})
                if tc.id == "98_mm_watcher_rollback_5p":
                    wasm_calls[-1] = ("export", {"paths": [str(td / "wrb.glb"), str(td / "wrb.png")], "scene": True, "size": 128, "view": "iso"})
                res_wasm, ms_wasm = run_mcp(WASM_AFTER, wasm_calls)
                for r in res_wasm:
                    assert not r["result"].get("isError", False), f"wasm after error: {r}"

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
                if tc.id == "98_mm_watcher_rollback_5p":
                    before_calls.append(("tx", {"action": "checkpoint", "tag": "good"}))
                    before_calls.append(("eval", {"code": "base = box(5, 5, 5)", "strict": True}))
                    before_calls.append(("tx", {"action": "rollback", "tag": "good"}))
                    before_calls.append(("export", {"path": str(td / "brb.glb"), "scene": True}))
                    before_calls.append(("export", {"path": str(td / "brb.png"), "scene": True, "size": 128}))

                res_before, ms_before = run_mcp([str(NATIVE_BEFORE)], before_calls)
                for r in res_before:
                    assert not r["result"].get("isError", False), f"main before error: {r}"

                # Verify PNG inline + files + trimesh watertightness + cross-ISA volume parity + journal
                assert len(res_after[0]["result"]["content"]) == 2 and res_after[0]["result"]["content"][1]["type"] == "image"
                assert len(res_wasm[0]["result"]["content"]) == 2 and res_wasm[0]["result"]["content"][1]["type"] == "image"
                for ext in tc.extra_formats:
                    assert (td / f"after.{ext}").stat().st_size > 100
                    assert (td / f"wasm.{ext}").stat().st_size > 100

                tm_glb = verify_with_trimesh(td / "after.glb", tc.is_scene)
                tm_wasm_glb = verify_with_trimesh(td / "wasm.glb", tc.is_scene)
                assert tm_glb["watertight"], f"after.glb not watertight in trimesh: {tm_glb}"
                assert tm_wasm_glb["watertight"], f"wasm.glb not watertight in trimesh: {tm_wasm_glb}"
                assert abs(tm_glb["faces"] - tm_wasm_glb["faces"]) <= max(6, int(0.01 * tm_glb["faces"])), (
                    f"native/WASM face mismatch: {tm_glb} vs {tm_wasm_glb}"
                )
                vol_rel = abs(tm_glb["volume"] - tm_wasm_glb["volume"]) / max(tm_glb["volume"], 1e-18)
                assert vol_rel < 5e-3, f"native/WASM volume mismatch: rel={vol_rel:.3e} ({tm_glb['volume']} vs {tm_wasm_glb['volume']})"

                if "stl" in tc.extra_formats:
                    tm_stl = verify_with_trimesh(td / "after.stl", False)
                    assert tm_stl["watertight"], f"after.stl not watertight in trimesh: {tm_stl}"

                journal = [json.loads(ln) for ln in log_path.read_text().splitlines() if ln.strip()]
                assert len(journal) == len(after_calls)
                if tc.inc_edit:
                    assert "stale" in res_after[1]["result"]["content"][0]["text"]
                    assert journal[1]["stale_render"] is True and journal[1]["stale_export"] is True

                tok_before = sum(len(ENC.encode(r["result"]["content"][0]["text"])) for r in res_before)
                tok_after = sum(len(ENC.encode(r["result"]["content"][0]["text"])) for r in res_after)

                m_parts = 1
                first_txt = res_after[0]["result"]["content"][0]["text"]
                for tok in first_txt.splitlines()[0].split():
                    if tok.startswith("parts="):
                        m_parts = int(tok.split("=")[1])

                # Measure incremental edit & drill-down tokens specifically where present
                edit_tok_b, edit_tok_a = None, None
                drill_tok_b, drill_tok_a = None, None
                if tc.inc_edit:
                    edit_idx_b = 1 + len(tc.extra_formats)
                    edit_tok_b = len(ENC.encode(res_before[edit_idx_b]["result"]["content"][0]["text"]))
                    edit_tok_a = len(ENC.encode(res_after[1]["result"]["content"][0]["text"]))
                if tc.drill_part:
                    drill_idx_b = 1 + len(tc.extra_formats) + (1 if tc.inc_edit else 0) + (1 if tc.inc_query else 0)
                    drill_idx_a = 1 + (1 if tc.inc_edit else 0) + (1 if tc.inc_query else 0)
                    drill_tok_b = len(ENC.encode(res_before[drill_idx_b]["result"]["content"][0]["text"]))
                    drill_tok_a = len(ENC.encode(res_after[drill_idx_a]["result"]["content"][0]["text"]))

                row = {
                    "id": tc.id,
                    "category": tc.category,
                    "unit": tc.scale_unit,
                    "parts": m_parts,
                    "view": tc.view,
                    "formats": list(tc.extra_formats),
                    "before_turns": len(before_calls),
                    "after_turns": len(after_calls),
                    "turn_ratio": round(len(before_calls) / len(after_calls), 3),
                    "before_tokens": tok_before,
                    "after_tokens": tok_after,
                    "token_reduction_pct": round((1 - tok_after / max(1, tok_before)) * 100, 2),
                    "edit_tok_before": edit_tok_b,
                    "edit_tok_after": edit_tok_a,
                    "drill_tok_before": drill_tok_b,
                    "drill_tok_after": drill_tok_a,
                    "native_ms": round(ms_after, 2),
                    "wasm_ms": round(ms_wasm, 2),
                    "main_ms": round(ms_before, 2),
                    "trimesh_faces": tm_glb["faces"],
                    "trimesh_watertight": True,
                    "trimesh_slice_layers": tm_glb["slice_layers_ok"],
                    "wasm_parity": True,
                }
                results.append(row)
                if idx % 10 == 0 or idx == 1:
                    print(
                        f"  [{idx:3d}/100] {tc.id:<34} parts={m_parts:<2} "
                        f"turns={len(before_calls)}->{len(after_calls)} "
                        f"toks={tok_before}->{tok_after} ms={ms_after:.1f} OK",
                        flush=True,
                    )
        except Exception as e:
            failures.append({"id": tc.id, "error": str(e)})
            print(f"  [{idx:3d}/100] {tc.id:<34} FAIL: {e}", flush=True)

    elapsed_s = time.perf_counter() - t_start

    def summarize_group(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {}
        b_turns = [r["before_turns"] for r in rows]
        a_turns = [r["after_turns"] for r in rows]
        t_ratios = [r["turn_ratio"] for r in rows]
        b_toks = [r["before_tokens"] for r in rows]
        a_toks = [r["after_tokens"] for r in rows]
        tok_red = [r["token_reduction_pct"] for r in rows]
        n_ms = [r["native_ms"] for r in rows]
        m_ms = [r["main_ms"] for r in rows]
        w_ms = [r["wasm_ms"] for r in rows]
        return {
            "n": len(rows),
            "median_before_turns": statistics.median(b_turns),
            "median_after_turns": statistics.median(a_turns),
            "median_turn_reduction_x": round(statistics.median(t_ratios), 2),
            "total_before_turns": sum(b_turns),
            "total_after_turns": sum(a_turns),
            "total_turn_reduction_x": round(sum(b_turns) / max(1, sum(a_turns)), 2),
            "median_before_tokens": round(statistics.median(b_toks), 1),
            "median_after_tokens": round(statistics.median(a_toks), 1),
            "median_token_reduction_pct": round(statistics.median(tok_red), 1),
            "total_before_tokens": sum(b_toks),
            "total_after_tokens": sum(a_toks),
            "total_token_reduction_pct": round((1 - sum(a_toks) / max(1, sum(b_toks))) * 100, 1),
            "median_main_ms": round(statistics.median(m_ms), 2),
            "median_native_ms": round(statistics.median(n_ms), 2),
            "p95_native_ms": round(sorted(n_ms)[int(0.95 * (len(n_ms) - 1))], 2),
            "median_wasm_ms": round(statistics.median(w_ms), 2),
        }

    single_rows = [r for r in results if r["parts"] <= 2]
    multi_rows = [r for r in results if r["parts"] >= 3]
    large_rows = [r for r in results if r["parts"] >= 10]
    edit_rows = [r for r in results if r["edit_tok_before"] is not None]
    drill_rows = [r for r in results if r["drill_tok_before"] is not None]

    edit_stats = {
        "n": len(edit_rows),
        "median_before_tokens": round(statistics.median(r["edit_tok_before"] for r in edit_rows), 1) if edit_rows else 0,
        "median_after_tokens": round(statistics.median(r["edit_tok_after"] for r in edit_rows), 1) if edit_rows else 0,
        "median_reduction_pct": round(statistics.median((1 - r["edit_tok_after"] / r["edit_tok_before"]) * 100 for r in edit_rows), 1) if edit_rows else 0,
    }
    drill_stats = {
        "n": len(drill_rows),
        "median_before_tokens": round(statistics.median(r["drill_tok_before"] for r in drill_rows), 1) if drill_rows else 0,
        "median_after_tokens": round(statistics.median(r["drill_tok_after"] for r in drill_rows), 1) if drill_rows else 0,
        "median_reduction_pct": round(statistics.median((1 - r["drill_tok_after"] / r["drill_tok_before"]) * 100 for r in drill_rows), 1) if drill_rows else 0,
    }

    summary = {
        "passed": len(results),
        "total": len(all_cases),
        "failed": len(failures),
        "elapsed_s": round(elapsed_s, 2),
        "all_100": summarize_group(results),
        "single_and_pair_parts_le2": summarize_group(single_rows),
        "multi_part_scenes_ge3": summarize_group(multi_rows),
        "large_scenes_ge10": summarize_group(large_rows),
        "incremental_edit_delta_first": edit_stats,
        "single_part_inspect_drilldown": drill_stats,
        "by_unit": {u: summarize_group([r for r in results if r["unit"] == u]) for u in ["um", "mm", "cm", "in", "m", "ft"]},
    }

    out_path = WT_ROOT / "bench/results/stress_matrix_100.json"
    out_path.write_text(json.dumps({"summary": summary, "failures": failures, "results": results}, indent=2) + "\n")

    print("\n================ 100-CASE MATRIX SUMMARY ================")
    print(json.dumps(summary, indent=2))
    print(f"Saved full 100-case report -> {out_path}")
    if failures:
        print("\nFAILURES:")
        for f in failures:
            print(" ", f)
        sys.exit(1)


if __name__ == "__main__":
    main()
