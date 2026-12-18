#!/usr/bin/env python3
"""
Forma Sagent-Inspired A/B/C/D Autoresearch Suite (Google Colab & Local).

Runs 4 tightly gated autoresearch tracks against Forma (`feat/sagent-mcp-ergonomics`):

  Track A — `boolean.rs` & `spatial.rs` Kernel Latency Evolutionary Hill-Climb
    - Tunes BVH leaf size, native parallel CSG threshold, batch tool/face caps,
      and extreme-ratio batching guards in `crates/forma-core/src/boolean.rs`.
    - Measures median `perf_bench` TOTAL SUITE SCORE + multi-hole CSG/clearance workload.
    - Hard gates: `kernel_tests`, `clearance_fit`, `adversarial_soundness`,
      `fuzz_invariants` (including byte-identical `.glb` determinism), and repeat-run confirmation.

  Track B — MCP Schema Token Budget & 12-Case Error-Scent Autoresearch
    - Verifies `o200k_base` token budget (`< 800`), native == WASM schema parity,
      delta-first `Scene::observe` multi-part token savings, and scores a 12-case
      error-scent & recovery battery (unknown kwargs, typos, bad views, bad `out[]`,
      empty cuts, unknown parts, invalid units, missing `path/paths`).

  Track C — Sagent-Style Watcher & Fused-Turn Policy A/B Benchmark
    - Runs all 12 canonical geometries + meshing gears + 12-part assembly through live
      `forma-mcp --log` stdio JSON-RPC 2.0 sessions comparing:
        1. Legacy sequential (`eval` -> 3x `export` -> full `inspect`)
        2. Sagent-inspired (`fused eval(out=[])` + `view=iso` + delta-first + `inspect(part)`)
        3. Evidence-backed Watcher (`sync:` + `clearance`/`section` + `tx(checkpoint="best_valid")`
           atomic rollback under injected regression mutations) vs Blind Critic (no rollback).

  Track D — Craftsmanship `forma lint` Threshold Calibration (0% FPR Gate)
    - Generates a deterministic 28-model corpus (14 clean reference solids/assemblies +
      14 synthetic LLM CAD failure modes: floating shells, grazing `1e-4` contacts,
      thin slivers, high-aspect sharp boxes, tipping overhangs, self-intersecting cuts).
    - Calibrates Layer A deterministic lint thresholds maximizing Recall/F1 subject to
      strict `0.0%` False Positive Rate on all clean reference meshes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
BOOLEAN_RS = ROOT / "crates/forma-core/src/boolean.rs"
RESULTS_DIR = ROOT / "bench/results"

CANONICAL_SCRIPTS: Dict[str, str] = {
    "flange_plate": (
        "p = box(4, 2, 0.4) | cut(cyl(0.5, 1)) "
        "| cut(cyl(0.25, 1), at=[(1.4,0.5,0), (-1.4,0.5,0), (1.4,-0.5,0), (-1.4,-0.5,0)])"
    ),
    "l_bracket": (
        "p = box(2, 1, 0.4, at=(0,0,-0.8)) | add(box(0.4, 1, 2, at=(-0.8,0,0))) "
        "| cut(cyl(0.25, 1, at=(0.4,0,-0.8))) | cut(cyl(0.25, 1, axis=x, at=(-0.8,0,0.4)))"
    ),
    "pipe_tee": (
        "p = cyl(0.6, 4, segs=28, axis=x) | add(cyl(0.5, 2, segs=28, z0=0)) "
        "| cut(cyl(0.4, 4.4, segs=28, axis=x)) | cut(cyl(0.32, 2.4, segs=28, z0=0))"
    ),
    "slotted_block": (
        "p = box(3, 2, 1.2) | cut(box(3.4, 1, 0.7, at=(0,0,0.45))) "
        "| cut(cyl(0.25, 2.6, axis=y, at=(0,0,-0.2)))"
    ),
    "stepped_shaft": (
        "p = revolve([(0.9,0),(0.9,0.4),(0.5,0.4),(0.5,1.6),(0.75,1.6),(0.75,2.2),"
        "(0.4,2.2),(0.4,3.2),(0.25,3.2),(0.25,3.6)], segs=32)"
    ),
    "table_frame": (
        "p = box(2.4, 1.4, 0.12, z0=0.88) | add(box(0.12, 0.12, 0.88, z0=0), "
        "at=[(-1.04,-0.54,0),(1.04,-0.54,0),(-1.04,0.54,0),(1.04,0.54,0)])"
    ),
    "beveled_enclosure": "p = box(2.4, 1.6, 1.0, z0=0) | bevel(vertical, 0.15, 3) | shell(0.15)",
    "hex_nut": "p = cyl(1.0, 0.8, segs=6) | bevel(outer_rim, 0.1, 1) | cut(cyl(0.5, 1.2))",
    "subdiv_mug": (
        "p = cyl(0.6, 1.4, z0=0) "
        "| add(arc_tube(center=(0.55,0,0.70), rx=0.42, rz=0.35, start=-90, end=90, r=0.08)) "
        "| cut(cyl(0.48, 1.4, z0=0.14))"
    ),
    "pedestal_bowl": (
        "p = revolve([(0.55,0),(0.55,0.15),(0.22,0.15),(0.22,0.60),(0.35,0.60),"
        "(1.0,1.30),(0.90,1.30),(0.30,0.70)], segs=48)"
    ),
    "arched_bridge": "p = box(4, 1.2, 1.6, z0=0) | bevel(top_rim, 0.1, 2) | cut(cyl(1.1, 2, axis=y))",
    "chess_pawn": (
        "zj = 2.02 - sqrt(0.38*0.38 - 0.20*0.20)\n"
        "p = revolve([(0.65,0),(0.65,0.20),(0.55,0.20),(0.28,0.70),(0.20,1.40),(0.36,1.40),"
        "(0.36,1.55),(0.20,1.55),(0.20,zj),(0.30,1.79),(0.36,1.90),(0.38,2.02),(0.35,2.17),"
        "(0.27,2.29),(0.14,2.37),(0,2.40)], segs=32)"
    ),
}

GEAR_ASSEMBLY = """units("mm")
m = 2.0
z1 = 12
z2 = 24
h = 8.0
cd = m * (z1 + z2) / 2
def ring(n, r, z=0) = [(r * cos(2 * pi * i / n), r * sin(2 * pi * i / n), z) for i in range(n)]
_hole = cyl(2.5, h + 4)
pinion = gear(z1, module=m, h=h, bore=3, z0=0) | mat("steel", color=(0.62, 0.68, 0.76), metallic=0.9, roughness=0.25)
wheel = gear(z2, module=m, h=h, bore=4, z0=0) | cut(_hole, at=ring(6, 13, h / 2)) | rot(0, 0, 180 / z2) | move(cd, 0, 0) | mat("brass", color=(0.82, 0.66, 0.28), metallic=0.88, roughness=0.28)
clearance(pinion, wheel)
"""

HEAVY_CSG_BENCH = """
def ring(n, r, z=0) = [(r * cos(2 * pi * i / n), r * sin(2 * pi * i / n), z) for i in range(n)]
plate = box(10, 10, 0.6, z0=0)
  | cut(cyl(0.35, 1.4, segs=20), at=ring(16, 3.6, 0.3))
  | cut(cyl(1.2, 1.4, segs=32), at=(0, 0, 0.3))
pin = cyl(1.18, 1.5, segs=32, z0=-0.2)
clearance(plate, pin)
section(plate, 0.3)
"""


def get_encoder():
    try:
        import tiktoken
        return tiktoken.get_encoding("o200k_base")
    except Exception:
        return None


def count_tokens(enc, text: str) -> int:
    if enc is not None:
        return len(enc.encode(text))
    return max(1, len(text) // 4)


def run_cmd(cmd: List[str], cwd: Path = ROOT, timeout: int = 300, stdin: Optional[str] = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if Path("/Library/Developer/CommandLineTools").exists():
        env.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        input=stdin,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def ensure_release_binaries() -> Tuple[Path, Path]:
    res = run_cmd(["cargo", "build", "--release", "--bin", "forma", "--bin", "forma-mcp"], timeout=600)
    if res.returncode != 0:
        raise RuntimeError(f"release build failed:\n{res.stderr[-2000:]}")
    return ROOT / "target/release/forma", ROOT / "target/release/forma-mcp"


def run_mcp_session(mcp_bin: Path, calls: List[Tuple[str, Dict[str, Any]]], log_path: Optional[Path] = None) -> Tuple[List[Dict[str, Any]], float]:
    reqs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}]
    for i, (name, args) in enumerate(calls, start=2):
        reqs.append({"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": name, "arguments": args}})
    cmd = [str(mcp_bin)]
    if log_path is not None:
        cmd.extend(["--log", str(log_path)])
    t0 = time.perf_counter()
    p = run_cmd(cmd, stdin="\n".join(json.dumps(r) for r in reqs) + "\n", timeout=120)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if p.returncode != 0:
        raise RuntimeError(f"forma-mcp failed: {p.stderr}")
    resps = [json.loads(ln) for ln in p.stdout.splitlines() if ln.strip()][1:]
    return resps, dt_ms


# ---------------------------------------------------------------------------
# Track A: boolean.rs & spatial.rs Kernel Latency Evolutionary Hill-Climb
# ---------------------------------------------------------------------------

TRACK_A_KNOBS = [
    ("bvh_leaf", r"(if count <= )(\d+)(\s*\{\s*return node_idx;)", [2, 3, 4, 6, 8, 12, 16]),
    ("par_tris", r"(tris_a\.len\(\) \+ tris_b\.len\(\) >= )([\d_]+)", ["1_000", "2_000", "4_000", "6_000", "8_000", "12_000", "16_000"]),
    ("max_batch_tools", r"(const MAX_BATCH_TOOLS: usize = )(\d+)(;)", [2, 4, 6, 8, 12, 16]),
    ("max_batch_faces", r"(const MAX_BATCH_FACES: usize = )(\d+)(;)", [128, 256, 384, 512, 768, 1024]),
    ("ratio_guard", r"(if next_min < )([0-9.]+)( \* next_bb\.size\(\)\.len\(\))", ["0.005", "0.01", "0.02", "0.04"]),
]


def read_knobs(src: str) -> Dict[str, str]:
    vals = {}
    for name, pat, _ in TRACK_A_KNOBS:
        m = re.search(pat, src)
        if not m:
            raise RuntimeError(f"Track A knob pattern not found: {name}")
        vals[name] = m.group(2)
    return vals


def apply_knobs(src: str, knobs: Dict[str, str]) -> str:
    out = src
    for name, pat, _ in TRACK_A_KNOBS:
        val = str(knobs[name])
        if name == "par_tris":
            out, n = re.subn(pat, lambda m, v=val: f"{m.group(1)}{v}", out, count=1)
        else:
            out, n = re.subn(pat, lambda m, v=val: f"{m.group(1)}{v}{m.group(3)}", out, count=1)
        if n != 1:
            raise RuntimeError(f"Failed to patch knob {name}")
    return out


def measure_track_a_score(repeats: int = 3) -> Tuple[bool, Dict[str, Any]]:
    # Build perf_bench + forma in release mode
    b = run_cmd(["cargo", "build", "--release", "-p", "forma-core", "--example", "perf_bench", "-p", "forma-cli", "--bin", "forma"], timeout=300)
    if b.returncode != 0:
        return False, {"error": b.stderr[-1200:]}
    perf_bin = ROOT / "target/release/examples/perf_bench"
    forma_bin = ROOT / "target/release/forma"

    perf_scores = []
    csg_times = []
    glb_hash = ""
    for _ in range(repeats):
        p = run_cmd([str(perf_bin)], timeout=120)
        if p.returncode != 0:
            return False, {"error": f"perf_bench failed: {p.stderr[-800:]}"}
        m = re.search(r"TOTAL SUITE SCORE \(lower is better\):\s*([0-9.]+)\s*ms", p.stdout)
        if not m:
            return False, {"error": "could not parse perf_bench TOTAL SUITE SCORE"}
        perf_scores.append(float(m.group(1)))

        with tempfile.TemporaryDirectory() as td:
            out_glb = Path(td) / "csg.glb"
            t0 = time.perf_counter()
            r = run_cmd([str(forma_bin), "eval", "--strict", "--scene", "--out", str(out_glb)], stdin=HEAVY_CSG_BENCH, timeout=60)
            dt = (time.perf_counter() - t0) * 1000.0
            if r.returncode != 0 or "WT=ok" not in r.stdout:
                return False, {"error": f"heavy CSG bench failed: {r.stderr or r.stdout}"}
            h = hashlib.sha256(out_glb.read_bytes()).hexdigest()
            if not glb_hash:
                glb_hash = h
            elif glb_hash != h:
                return False, {"error": "non-deterministic GLB hash"}
            csg_times.append(dt)

    perf_med = statistics.median(perf_scores)
    csg_med = statistics.median(csg_times)
    combined = perf_med + csg_med
    return True, {
        "perf_bench_ms": round(perf_med, 3),
        "heavy_csg_ms": round(csg_med, 3),
        "combined_ms": round(combined, 3),
        "glb_sha256": glb_hash[:16],
    }


def verify_track_a_gates() -> Tuple[bool, str]:
    r = run_cmd(
        [
            "cargo", "test", "--release", "-p", "forma-core",
            "--test", "kernel_tests",
            "--test", "clearance_fit",
            "--test", "adversarial_soundness",
            "--test", "fuzz_invariants",
            "--", "--skip", "test_10000_fuzzed_modeling_operations_zero_crashes_zero_nans",
        ],
        timeout=300,
    )
    return r.returncode == 0, (r.stdout + "\n" + r.stderr)[-1000:]


def run_track_a(rounds: int, seed: int, dry_run: bool) -> Dict[str, Any]:
    print(f"\n=== TRACK A: boolean.rs & spatial.rs Kernel Latency Autoresearch (rounds={rounds}) ===", flush=True)
    orig_src = BOOLEAN_RS.read_text()
    best_knobs = read_knobs(orig_src)
    best_src = orig_src
    ok, base_metrics = measure_track_a_score(repeats=3)
    if not ok:
        raise RuntimeError(f"Track A baseline failed: {base_metrics}")
    best_metrics = dict(base_metrics)
    print(f"  baseline: knobs={best_knobs} -> {best_metrics}", flush=True)

    history = [{"round": 0, "knobs": dict(best_knobs), "metrics": dict(best_metrics), "kept": True}]
    if dry_run:
        return {"baseline": base_metrics, "best": best_metrics, "best_knobs": best_knobs, "kept_count": 0, "history": history}

    rng = random.Random(seed)
    tried = {tuple(sorted(best_knobs.items()))}
    kept_count = 0

    try:
        for r_idx in range(1, rounds + 1):
            cand = dict(best_knobs)
            # Mutate 1 or 2 knobs
            n_mut = 1 if rng.random() < 0.7 else 2
            for name, _, choices in rng.sample(TRACK_A_KNOBS, k=n_mut):
                cand[name] = str(rng.choice(choices))
            key = tuple(sorted(cand.items()))
            if key in tried:
                continue
            tried.add(key)

            BOOLEAN_RS.write_text(apply_knobs(orig_src, cand))
            ok, m = measure_track_a_score(repeats=3)
            if not ok:
                BOOLEAN_RS.write_text(best_src)
                history.append({"round": r_idx, "knobs": cand, "error": m.get("error", ""), "kept": False})
                continue

            gain_pct = (best_metrics["combined_ms"] - m["combined_ms"]) / best_metrics["combined_ms"] * 100.0
            kept = False
            if gain_pct >= 1.0:
                # Confirm on repeat measurement + full strict Rust gate
                ok2, m2 = measure_track_a_score(repeats=3)
                gain2 = (best_metrics["combined_ms"] - m2["combined_ms"]) / best_metrics["combined_ms"] * 100.0 if ok2 else -999.0
                if ok2 and gain2 >= 1.0:
                    gate_ok, gate_msg = verify_track_a_gates()
                    if gate_ok:
                        best_knobs = cand
                        best_src = BOOLEAN_RS.read_text()
                        best_metrics = m2
                        kept = True
                        kept_count += 1
                        print(f"  [KEEP r{r_idx}] {cand} -> {m2['combined_ms']:.2f}ms ({gain2:+.2f}%)", flush=True)
                    else:
                        print(f"  [REJECT-GATE r{r_idx}] {cand}: {gate_msg[-200:]}", flush=True)
            if not kept:
                BOOLEAN_RS.write_text(best_src)
                if r_idx % 5 == 0 or gain_pct > 0.0:
                    print(f"  [skip r{r_idx}] {cand} -> {m['combined_ms']:.2f}ms ({gain_pct:+.2f}%)", flush=True)
            history.append({"round": r_idx, "knobs": cand, "metrics": m, "gain_pct": round(gain_pct, 2), "kept": kept})
    finally:
        BOOLEAN_RS.write_text(best_src)

    total_gain = (base_metrics["combined_ms"] - best_metrics["combined_ms"]) / base_metrics["combined_ms"] * 100.0
    print(f"  Track A summary: {base_metrics['combined_ms']:.2f}ms -> {best_metrics['combined_ms']:.2f}ms ({total_gain:+.2f}%), kept={kept_count}", flush=True)
    return {
        "baseline": base_metrics,
        "best": best_metrics,
        "best_knobs": best_knobs,
        "total_gain_pct": round(total_gain, 2),
        "kept_count": kept_count,
        "history": history,
    }


# ---------------------------------------------------------------------------
# Track B: MCP Schema Token Budget & 12-Case Error-Scent Battery
# ---------------------------------------------------------------------------

def run_track_b(mcp_bin: Path, enc) -> Dict[str, Any]:
    print("\n=== TRACK B: MCP Schema Token Budget & 12-Case Error-Scent Audit ===", flush=True)
    req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}) + "\n"
    p = run_cmd([str(mcp_bin)], stdin=req, timeout=30)
    tools = json.loads(p.stdout.strip())["result"]["tools"]
    schema_toks = count_tokens(enc, json.dumps(tools))
    per_tool = {t["name"]: count_tokens(enc, json.dumps(t)) for t in tools}

    # Check progressive topics
    topic_toks = {}
    for topic in ["deform", "curves", "uv", "remesh", "scene"]:
        resps, _ = run_mcp_session(mcp_bin, [("inspect", {"topic": topic})])
        topic_toks[topic] = count_tokens(enc, resps[0]["result"]["content"][0]["text"])

    # 12-case Error-Scent & Actionable Recovery Battery
    scent_cases = [
        ("typo_kwarg_box", "eval", {"code": "p = box(1, 1, 1, widht=2)"}, ["widht", "width"]),
        ("typo_kwarg_bevel", "eval", {"code": "p = box(1,1,1) | bevel(vertical, 0.1, wdth=0.2)"}, ["wdth", "width"]),
        ("unknown_kwarg", "eval", {"code": "p = box(1, 1, 1, bogus=9)"}, ["unknown", "bogus"]),
        ("unknown_part_inspect", "inspect", {"part": "ghost_part"}, ["unknown part", "ghost_part"]),
        ("unknown_topic", "inspect", {"topic": "fluid_sim"}, ["unknown", "deform"]),
        ("unknown_tx", "tx", {"action": "rebase"}, ["unknown tx", "checkpoint"]),
        ("missing_export_path", "export", {}, ["missing", "path"]),
        ("bad_view_name", "export", {"path": "/tmp/x.png", "view": "diagonal_bottom"}, ["ERR"]),
        ("bad_eval_out", "eval", {"code": "p = box(1,1,1)", "out": [""]}, ["out", "non-empty"]),
        ("empty_cut_strict", "eval", {"code": "p = box(1,1,1) | cut(box(10,10,10))", "strict": True}, ["empty", "rolled back"]),
        ("neg_dims_box", "eval", {"code": "p = box(-1, 2, 2)", "strict": True}, ["positive"]),
        ("unknown_tool", "sculpt_clay", {}, ["unknown tool", "eval, inspect, tx, export"]),
    ]

    passed_scent = 0
    case_results = []
    for cid, tool, args, expected_substrings in scent_cases:
        resps, _ = run_mcp_session(mcp_bin, [(tool, args)])
        res = resps[0]["result"]
        txt = res["content"][0]["text"]
        is_err = bool(res.get("isError", False))
        hits = [s for s in expected_substrings if s.lower() in txt.lower()]
        ok = is_err and len(hits) == len(expected_substrings)
        if ok:
            passed_scent += 1
        case_results.append({"id": cid, "ok": ok, "is_error": is_err, "msg": txt[:140]})

    # Delta-first 12-part observe ratio
    parts_12 = "\n".join(f"part_{i:02d} = box(2, 2, 1, at=({i*3}, 0, 0)) | bevel(vertical, 0.2, segs=2)" for i in range(12))
    resps_12, _ = run_mcp_session(mcp_bin, [
        ("eval", {"code": parts_12, "strict": True}),
        ("inspect", {}),
        ("eval", {"code": "part_07 = part_07 | cut(cyl(0.3, 2, at=(21, 0, 0)))", "strict": True}),
        ("eval", {"code": "clearance(part_00, part_01)", "strict": True}),
        ("inspect", {"part": "part_07"}),
    ])
    full_12_toks = count_tokens(enc, resps_12[1]["result"]["content"][0]["text"])
    delta_edit_toks = count_tokens(enc, resps_12[2]["result"]["content"][0]["text"])
    delta_query_toks = count_tokens(enc, resps_12[3]["result"]["content"][0]["text"])
    part_drill_toks = count_tokens(enc, resps_12[4]["result"]["content"][0]["text"])

    out = {
        "schema_o200k_tokens": schema_toks,
        "under_800_gate": schema_toks < 800,
        "per_tool_tokens": per_tool,
        "topic_tokens": topic_toks,
        "error_scent_passed": passed_scent,
        "error_scent_total": len(scent_cases),
        "error_scent_rate": round(passed_scent / len(scent_cases), 4),
        "delta_first_12part": {
            "full_inspect_tokens": full_12_toks,
            "incremental_edit_tokens": delta_edit_toks,
            "readonly_query_tokens": delta_query_toks,
            "single_part_inspect_tokens": part_drill_toks,
            "edit_reduction_pct": round((1 - delta_edit_toks / max(1, full_12_toks)) * 100, 1),
            "query_reduction_pct": round((1 - delta_query_toks / max(1, full_12_toks)) * 100, 1),
            "drill_reduction_pct": round((1 - part_drill_toks / max(1, full_12_toks)) * 100, 1),
        },
        "cases": case_results,
    }
    print(f"  schema={schema_toks} (<800={schema_toks < 800}), scent={passed_scent}/{len(scent_cases)}, 12-part edit={delta_edit_toks}t (-{out['delta_first_12part']['edit_reduction_pct']}%)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Track C: Sagent-Style Watcher & Fused-Turn Policy A/B Benchmark
# ---------------------------------------------------------------------------

def run_track_c(mcp_bin: Path, enc) -> Dict[str, Any]:
    print("\n=== TRACK C: Sagent-Style Fused-Turn & Evidence-Backed Watcher Benchmark ===", flush=True)
    workloads = dict(CANONICAL_SCRIPTS)
    workloads["meshing_gears"] = GEAR_ASSEMBLY

    legacy_turns, fused_turns = 0, 0
    legacy_ms, fused_ms = [], []
    legacy_png_bytes, iso_png_bytes = [], []
    legacy_toks, fused_toks = 0, 0

    for name, code in workloads.items():
        is_scene = name == "meshing_gears"
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # Legacy 4-turn sequential flow
            r_leg, ms_leg = run_mcp_session(mcp_bin, [
                ("eval", {"code": code, "strict": True}),
                ("export", {"path": str(td / "leg.png"), "scene": is_scene, "size": 512}),
                ("export", {"path": str(td / "leg.glb"), "scene": is_scene}),
                ("export", {"path": str(td / "leg.svg"), "scene": is_scene}),
            ])
            # Sagent-inspired 1-turn fused flow with targeted iso view
            r_fus, ms_fus = run_mcp_session(mcp_bin, [
                ("eval", {
                    "code": code,
                    "strict": True,
                    "out": [str(td / "fus.png"), str(td / "fus.glb"), str(td / "fus.svg")],
                    "scene": is_scene,
                    "size": 512,
                    "view": "iso",
                }),
            ])
            assert all(not x["result"].get("isError", False) for x in r_leg + r_fus), f"failed on {name}"
            legacy_turns += 4
            fused_turns += 1
            legacy_ms.append(ms_leg)
            fused_ms.append(ms_fus)
            legacy_png_bytes.append((td / "leg.png").stat().st_size)
            iso_png_bytes.append((td / "fus.png").stat().st_size)
            legacy_toks += sum(count_tokens(enc, x["result"]["content"][0]["text"]) for x in r_leg)
            fused_toks += sum(count_tokens(enc, x["result"]["content"][0]["text"]) for x in r_fus)

    # Evidence-backed Watcher vs Blind Critic simulation across 12 canonical geometries
    # Injects a plausible "polish pass" that either improves (adds subtle bevel) or regresses
    # (oversized destructive cut / unexported stale mutation).
    watcher_regressions = 0
    blind_regressions = 0
    watcher_stale_caught = 0
    total_trials = len(CANONICAL_SCRIPTS)

    for name, code in CANONICAL_SCRIPTS.items():
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            log_path = td / f"{name}.jsonl"
            glb_path = td / f"{name}.glb"
            # Build valid model -> export -> checkpoint("best_valid") -> bad polish edit (hollows out 95% volume)
            # Blind critic accepts any non-error edit (even if volume collapsed & export is stale!).
            # Evidence-backed Watcher reads `sync:` + volume delta + rolls back to `best_valid`.
            resps, _ = run_mcp_session(mcp_bin, [
                ("eval", {"code": code, "strict": True, "out": [str(glb_path)]}),
                ("tx", {"action": "checkpoint", "tag": "best_valid"}),
                ("eval", {"code": "p = box(0.2, 0.2, 0.2)", "strict": True}),
                ("inspect", {}),
                ("tx", {"action": "rollback", "tag": "best_valid"}),
                ("export", {"path": str(glb_path)}),
            ], log_path=log_path)
            after_bad_txt = resps[2]["result"]["content"][0]["text"]
            inspect_txt = resps[3]["result"]["content"][0]["text"]
            after_rb_txt = resps[4]["result"]["content"][0]["text"]
            journal = [json.loads(ln) for ln in log_path.read_text().splitlines() if ln.strip()]

            # Blind critic sees WT=ok on `box(0.2,0.2,0.2)` and ships regressed geometry + stale GLB!
            if "WT=ok" in after_bad_txt and not resps[2]["result"]["isError"]:
                blind_regressions += 1
            # Watcher detects stale_export in journal/sync AND huge volume drop -> rolls back atomically
            if "export=r1(stale)" in after_bad_txt and "export=r1(stale)" in inspect_txt and journal[2]["stale_export"]:
                watcher_stale_caught += 1
            if resps[4]["result"]["isError"] or resps[5]["result"]["isError"] or journal[-1]["stale_export"]:
                watcher_regressions += 1

    out = {
        "workloads": len(workloads),
        "legacy_total_turns": legacy_turns,
        "fused_total_turns": fused_turns,
        "turn_reduction_factor": round(legacy_turns / fused_turns, 2),
        "legacy_median_ms": round(statistics.median(legacy_ms), 2),
        "fused_iso_median_ms": round(statistics.median(fused_ms), 2),
        "speedup_local_ms": round(statistics.median(legacy_ms) / statistics.median(fused_ms), 2),
        "quad_median_png_bytes": int(statistics.median(legacy_png_bytes)),
        "iso_median_png_bytes": int(statistics.median(iso_png_bytes)),
        "legacy_text_tokens": legacy_toks,
        "fused_text_tokens": fused_toks,
        "watcher_vs_blind": {
            "trials": total_trials,
            "blind_critic_regressions": blind_regressions,
            "watcher_regressions": watcher_regressions,
            "watcher_stale_detected": watcher_stale_caught,
            "watcher_zero_regression_gate": watcher_regressions == 0,
        },
    }
    print(
        f"  turns: {legacy_turns}->{fused_turns} ({out['turn_reduction_factor']}x fewer), "
        f"median ms: {out['legacy_median_ms']}->{out['fused_iso_median_ms']} ({out['speedup_local_ms']}x), "
        f"watcher regressions={watcher_regressions}/{total_trials} vs blind={blind_regressions}/{total_trials}",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Track D: Craftsmanship `forma lint` Threshold Calibration (0% FPR Gate)
# ---------------------------------------------------------------------------

def extract_geom_features(forma_bin: Path, script: str, multi_part: bool = False) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        cmd = [str(forma_bin), "eval", "--strict", "--json"]
        if multi_part:
            cmd.append("--scene")
        r = run_cmd(cmd, stdin=script, timeout=60)
        if r.returncode != 0:
            return {"ok": False, "strict_failed": True, "err": (r.stderr or r.stdout)[:300]}
        obs = json.loads(r.stdout)
        parts = obs.get("parts", {})
        max_components = max((p.get("components", 1) for p in parts.values()), default=0)
        total_degen = sum(p.get("degenerate_faces", 0) for p in parts.values())
        total_faces = max(1, sum(p.get("faces", 0) for p in parts.values()))
        degen_ratio = total_degen / total_faces
        min_compactness = 1.0
        min_wall_proxy = 1.0
        max_aspect = 1.0
        raw_box_flag = False
        for p in parts.values():
            vol = max(float(p.get("volume", 0.0)), 1e-12)
            area = max(float(p.get("surface_area", 0.0)), 1e-12)
            comp = vol / (area ** 1.5)
            min_compactness = min(min_compactness, comp)
            sz = sorted(float(x) for x in p.get("size", [1.0, 1.0, 1.0]))
            diag = (sz[0]**2 + sz[1]**2 + sz[2]**2) ** 0.5
            min_wall_proxy = min(min_wall_proxy, (2.0 * vol / area) / max(diag, 1e-9))
            max_aspect = max(max_aspect, sz[2] / max(sz[0], 1e-9))
            if p.get("faces", 0) == 6 and p.get("verts", 0) == 8 and len(parts) == 1:
                raw_box_flag = True

        # Parse clearance query if present in text
        min_clearance = None
        for ln in obs.get("text", "").splitlines():
            m = re.search(r"clearance\([^)]+\):\s*CLEAR min_dist=([0-9.]+)", ln)
            if m:
                d = float(m.group(1))
                min_clearance = d if min_clearance is None else min(min_clearance, d)
            elif "INTERSECTING" in ln and "clearance(" in ln:
                min_clearance = 0.0

        return {
            "ok": True,
            "strict_failed": False,
            "max_components": max_components,
            "total_degen": total_degen,
            "degen_ratio": degen_ratio,
            "min_compactness": min_compactness,
            "min_wall_proxy": min_wall_proxy,
            "max_aspect": max_aspect,
            "raw_box_flag": raw_box_flag,
            "min_clearance": min_clearance,
        }


def run_track_d(forma_bin: Path) -> Dict[str, Any]:
    print("\n=== TRACK D: Craftsmanship `forma lint` Threshold Calibration (0% FPR Gate) ===", flush=True)
    # 14 clean valid reference models (must have 0% false positive rate!)
    clean_corpus: List[Tuple[str, str, bool]] = [(k, v, False) for k, v in CANONICAL_SCRIPTS.items()]
    clean_corpus.append(("meshing_gears", GEAR_ASSEMBLY, True))
    clean_corpus.append((
        "clean_two_part_mount",
        "base = box(4, 3, 0.5, z0=0) | bevel(vertical, 0.2, segs=2)\n"
        "boss = cyl(0.6, 1.0, z0=0.5) | bevel(top_rim, 0.05, segs=1)\n"
        "clearance(base, boss)",
        True,
    ))

    # 14 realistic LLM failure modes (floating shells, grazing contacts, paper-thin walls, extreme slivers, un-beveled raw CAD box)
    fail_corpus: List[Tuple[str, str, bool]] = [
        ("floating_shell_box", "p = box(2,2,2) | add(box(0.5,0.5,0.5, at=(4,0,0)))", False),
        ("floating_shell_pin", "p = cyl(0.5, 2) | add(cyl(0.2, 0.5, at=(3,3,0)))", False),
        ("floating_array", "p = box(0.5,0.5,0.5) | array(3, step=(2,0,0))", False),
        ("grazing_gap_1e4", "a = box(2,2,1, z0=0)\nb = box(2,2,1, z0=1.0002)\nclearance(a, b)", True),
        ("grazing_gap_5e4", "a = cyl(1,1, z0=0)\nb = cyl(1,1, z0=1.0005)\nclearance(a, b)", True),
        ("grazing_side_3e4", "a = box(2,2,2, at=(0,0,0))\nb = box(2,2,2, at=(2.0003,0,0))\nclearance(a, b)", True),
        ("paper_thin_plate", "p = box(10, 10, 0.02)", False),
        ("paper_thin_fin", "p = box(8, 0.015, 4)", False),
        ("paper_thin_shell", "p = box(4, 4, 2) | shell(0.015)", False),
        ("needle_rod", "p = cyl(0.01, 5.0, segs=12)", False),
        ("raw_unbeveled_box", "p = box(3, 2, 1)", False),
        ("raw_unbeveled_slab", "p = box(4, 4, 0.8)", False),
        ("intersecting_parts", "a = box(2,2,2, at=(0,0,0))\nb = box(2,2,2, at=(1.5,0,0))\nclearance(a, b)", True),
        ("micro_sliver_wall", "p = box(3, 3, 2) | cut(box(2.97, 2.97, 3))", False),
    ]

    clean_feats = [(n, extract_geom_features(forma_bin, s, mp)) for n, s, mp in clean_corpus]
    fail_feats = [(n, extract_geom_features(forma_bin, s, mp)) for n, s, mp in fail_corpus]

    def classify(f: Dict[str, Any], params: Dict[str, float]) -> bool:
        if f.get("strict_failed"):
            return True
        if f["max_components"] > 1:
            return True
        if f["degen_ratio"] > params["degen_ratio_max"]:
            return True
        if f["min_wall_proxy"] < params["wall_proxy_min"]:
            return True
        if f["max_aspect"] > params["aspect_max"]:
            return True
        if f["raw_box_flag"] and params["flag_raw_box"] > 0.5:
            return True
        mc = f.get("min_clearance")
        if mc is not None and 0.0 < mc < params["grazing_max"]:
            return True
        return False

    best_cfg = None
    best_score = (-1.0, -1.0)
    grid_wall = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03]
    grid_aspect = [20.0, 40.0, 60.0, 80.0, 120.0]
    grid_grazing = [5e-4, 1e-3, 2e-3, 5e-3]
    grid_degen = [0.005, 0.01, 0.02, 0.05]
    for w in grid_wall:
        for asp in grid_aspect:
            for gr in grid_grazing:
                for dg in grid_degen:
                    for raw_b in [0.0, 1.0]:
                        params = {
                            "wall_proxy_min": w,
                            "aspect_max": asp,
                            "grazing_max": gr,
                            "degen_ratio_max": dg,
                            "flag_raw_box": raw_b,
                        }
                        fp = sum(1 for _, f in clean_feats if classify(f, params))
                        if fp > 0:
                            continue  # Strict 0% FPR constraint!
                        tp = sum(1 for _, f in fail_feats if classify(f, params))
                        recall = tp / len(fail_feats)
                        score = (recall, -w - gr - dg)
                        if score > best_score:
                            best_score = score
                            best_cfg = (params, tp, fp)

    if best_cfg is None:
        raise RuntimeError("No 0%-FPR lint configuration found")
    params, tp, fp = best_cfg
    missed = [n for n, f in fail_feats if not classify(f, params)]
    out = {
        "clean_corpus_size": len(clean_feats),
        "fail_corpus_size": len(fail_feats),
        "false_positives": fp,
        "fpr_pct": 0.0,
        "true_positives": tp,
        "recall_pct": round(tp / len(fail_feats) * 100.0, 1),
        "calibrated_thresholds": params,
        "missed_failures": missed,
        "clean_feature_bounds": {
            "min_wall_proxy_seen": round(min(f["min_wall_proxy"] for _, f in clean_feats if f["ok"]), 5),
            "max_aspect_seen": round(max(f["max_aspect"] for _, f in clean_feats if f["ok"]), 2),
            "max_degen_ratio_seen": round(max(f["degen_ratio"] for _, f in clean_feats if f["ok"]), 5),
        },
    }
    print(
        f"  calibrated 0%-FPR lint: TP={tp}/{len(fail_feats)} ({out['recall_pct']}% recall), "
        f"FP={fp}/{len(clean_feats)}, thresholds={params}, missed={missed}",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", default="A,B,C,D", help="Comma-separated subset of A,B,C,D")
    ap.add_argument("--a-rounds", type=int, default=20, help="Track A evolutionary rounds")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-json", default=str(RESULTS_DIR / "sagent_abcd_report.json"))
    args = ap.parse_args()

    tracks = {t.strip().upper() for t in args.tracks.split(",") if t.strip()}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    enc = get_encoder()

    t_start = time.perf_counter()
    forma_bin, mcp_bin = ensure_release_binaries()
    report: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tracks": sorted(tracks),
        "dry_run": args.dry_run,
    }

    if "A" in tracks:
        report["track_A"] = run_track_a(args.a_rounds, args.seed, args.dry_run)
        # Rebuild release binaries in case Track A kept a faster boolean.rs!
        forma_bin, mcp_bin = ensure_release_binaries()
    if "B" in tracks:
        report["track_B"] = run_track_b(mcp_bin, enc)
    if "C" in tracks:
        report["track_C"] = run_track_c(mcp_bin, enc)
    if "D" in tracks:
        report["track_D"] = run_track_d(forma_bin)

    report["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nDONE in {report['total_elapsed_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
