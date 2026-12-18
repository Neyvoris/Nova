#!/usr/bin/env python3
"""End-to-End MCP Agent Experience (AX) Eval Harness for Forma.

Inspired by Firegoat's MCP eval methodology ("What makes a great MCP server?"):
instead of evaluating Forma via CLI code blocks, this harness connects a real
tool-calling agent loop directly to `forma-mcp` (native or WASM) over JSON-RPC
stdio, captures `FORMA_MCP_LOG` traces, and grades every task on:
  - End-to-end pass rate (artifact validity + watertightness + clean lint + no stale exports)
  - Total tokens per passing task (prompt + completion across all turns)
  - Turn count, MCP tool breakdown, `inspect(topic=...)` detours, tool errors
  - MCP bailout rate (how often the agent reaches for a fallback `bash` tool)

Modes:
  # Offline deterministic self-test (no API key needed; verifies all 5 tasks + graders via real MCP):
  python3 bench/eval_mcp_ax.py --self-test --server target/debug/forma-mcp

  # Live single-server run via OpenRouter:
  python3 bench/eval_mcp_ax.py --model anthropic/claude-haiku-5.5 --server target/release/forma-mcp

  # Paired A/B run comparing two MCP servers (e.g., native vs WASM, or old vs new binary):
  python3 bench/eval_mcp_ax.py --model anthropic/claude-haiku-5.5 \\
      --server-a "target/release/forma-mcp" --label-a native \\
      --server-b "node bin/forma-mcp.mjs"   --label-b wasm
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tests" / "e2e"))
import helpers as e2e_helpers  # noqa: E402

RESULTS_DIR = REPO_ROOT / "bench" / "results"
DEFAULT_OUT = RESULTS_DIR / "mcp_ax_trials.jsonl"

SYSTEM_PROMPT_MCP_AX = (
    "You are a precision 3D CAD agent connected to the Forma MCP server (`eval`, `inspect`, `tx`, `export`). "
    "Complete the user's 3D modeling task accurately in as few turns as possible using the Forma MCP tools. "
    "Ensure all requested files are written to disk, watertight, free of lint defects, and up-to-date "
    "(no stale renders or exports after your final edit). When finished, summarize what you built."
)


@dataclass
class AxTask:
    task_id: str
    title: str
    prompt: str
    setup: Callable[[Path], None]
    grade: Callable[[Path, List[Dict[str, Any]], Dict[str, Any]], Tuple[bool, List[str]]]
    oracle_calls: Callable[[Path], List[Tuple[str, Dict[str, Any]]]]


@dataclass
class AxTrialResult:
    arm: str
    model: str
    task_id: str
    passed: bool
    reasons: List[str]
    schema_tokens: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    turns: int
    mcp_calls: int
    eval_calls: int
    inspect_calls: int
    inspect_topic_calls: int
    tx_calls: int
    export_calls: int
    mcp_errors: int
    bailout_calls: int
    stale_render_end: bool
    stale_export_end: bool
    wall_ms: float
    tool_breakdown: Dict[str, int] = field(default_factory=dict)


def _check_glb(path: Path) -> Tuple[bool, str]:
    if not path.is_file():
        return False, f"missing GLB '{path.name}'"
    data = path.read_bytes()
    if len(data) < 100 or data[:4] != b"glTF":
        return False, f"invalid GLB header/size in '{path.name}' ({len(data)} bytes)"
    return True, ""


def _check_png(path: Path) -> Tuple[bool, str]:
    if not path.is_file():
        return False, f"missing PNG '{path.name}'"
    data = path.read_bytes()
    if len(data) < 200 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return False, f"invalid PNG header/size in '{path.name}' ({len(data)} bytes)"
    return True, ""


def _check_svg(path: Path) -> Tuple[bool, str]:
    if not path.is_file():
        return False, f"missing SVG '{path.name}'"
    txt = path.read_text(encoding="utf-8", errors="replace")
    if "<svg" not in txt or len(txt) < 200:
        return False, f"invalid SVG '{path.name}'"
    return True, ""


def _check_step(path: Path) -> Tuple[bool, str]:
    if not path.is_file():
        return False, f"missing STEP '{path.name}'"
    txt = path.read_text(encoding="utf-8", errors="replace")
    if "ISO-10303-21;" not in txt:
        return False, f"invalid STEP '{path.name}'"
    return True, ""


def _write_ascii_stl_box(path: Path, sx: float = 2.0, sy: float = 2.0, sz: float = 2.0) -> None:
    """Write a watertight binary STL box centered at origin for import/bisect tests."""
    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
    v = [
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
        (-hx, -hy, hz),  (hx, -hy, hz),  (hx, hy, hz),  (-hx, hy, hz),
    ]
    tris = [
        # bottom (-Z)
        (0, 2, 1), (0, 3, 2),
        # top (+Z)
        (4, 5, 6), (4, 6, 7),
        # front (-Y)
        (0, 1, 5), (0, 5, 4),
        # back (+Y)
        (2, 3, 7), (2, 7, 6),
        # left (-X)
        (0, 4, 7), (0, 7, 3),
        # right (+X)
        (1, 2, 6), (1, 6, 5),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(b"forma_ax_test_box".ljust(80, b"\x00"))
        f.write(struct.pack("<I", len(tris)))
        for i0, i1, i2 in tris:
            p0, p1, p2 = v[i0], v[i1], v[i2]
            e1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
            e2 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
            nx = e1[1] * e2[2] - e1[2] * e2[1]
            ny = e1[2] * e2[0] - e1[0] * e2[2]
            nz = e1[0] * e2[1] - e1[1] * e2[0]
            ln = (nx * nx + ny * ny + nz * nz) ** 0.5 or 1.0
            f.write(struct.pack("<3f3f3f3fH", nx / ln, ny / ln, nz / ln, *p0, *p1, *p2, 0))


def _grade_common(
    journal: List[Dict[str, Any]],
    final_inspect: Dict[str, Any],
    *,
    min_parts: int = 1,
    require_clean_lint: bool = True,
    require_fresh_sync: bool = True,
) -> List[str]:
    errs: List[str] = []
    if not journal:
        errs.append("no MCP tool calls recorded")
        return errs
    if require_fresh_sync:
        last = journal[-1]
        if last.get("stale_render"):
            errs.append("session ended with stale_render=true")
        if last.get("stale_export"):
            errs.append("session ended with stale_export=true")
    inspect_txt = final_inspect.get("inspect_text", "")
    if "WT=BAD" in inspect_txt or "ERR [" in inspect_txt:
        errs.append("final scene has non-watertight/invalid solid")
    parts_count = final_inspect.get("parts_count", 0)
    if parts_count < min_parts:
        errs.append(f"expected >= {min_parts} part(s), got {parts_count}")
    if require_clean_lint:
        lint_txt = final_inspect.get("lint_text", "")
        if final_inspect.get("lint_supported", True):
            if "OK lint: 0 findings" not in lint_txt:
                errs.append(f"final scene failed lint: {lint_txt.splitlines()[0] if lint_txt else 'empty'}")
    return errs


def build_ax_tasks() -> List[AxTask]:
    """5 end-to-end MCP AX tasks covering Firegoat's findings on Forma."""

    # T1: Multi-part assembly + nested output directory + clean contacts
    def t1_grade(wd: Path, journal: List[Dict[str, Any]], final: Dict[str, Any]) -> Tuple[bool, List[str]]:
        errs = _grade_common(journal, final, min_parts=3)
        for ok, msg in [
            _check_glb(wd / "exports" / "assembly.glb"),
            _check_png(wd / "exports" / "preview.png"),
        ]:
            if not ok:
                errs.append(msg)
        return len(errs) == 0, errs

    def t1_oracle(wd: Path) -> List[Tuple[str, Dict[str, Any]]]:
        return [
            (
                "eval",
                {
                    "code": (
                        "base = box(4, 4, 0.5, z0=0) | bevel(vertical, 0.2)\n"
                        "pillar = cyl(0.6, 2.0, segs=24) | on(base)\n"
                        "cap = box(2.4, 2.4, 0.4) | bevel(vertical, 0.15) | on(pillar)"
                    ),
                    "strict": True,
                    "out": [str(wd / "exports" / "assembly.glb"), str(wd / "exports" / "preview.png")],
                    "scene": True,
                    "size": 256,
                    "view": "iso",
                },
            )
        ]

    # T2: Iterative edit + zero stale render/export leaks
    def t2_grade(wd: Path, journal: List[Dict[str, Any]], final: Dict[str, Any]) -> Tuple[bool, List[str]]:
        errs = _grade_common(journal, final, min_parts=2)
        for ok, msg in [
            _check_glb(wd / "out" / "bracket.glb"),
            _check_png(wd / "out" / "bracket.png"),
        ]:
            if not ok:
                errs.append(msg)
        evals = [r for r in journal if r.get("tool") == "eval" and r.get("ok")]
        if len(evals) < 2:
            errs.append(f"expected >= 2 successful eval steps (build + edit), got {len(evals)}")
        return len(errs) == 0, errs

    def t2_oracle(wd: Path) -> List[Tuple[str, Dict[str, Any]]]:
        return [
            (
                "eval",
                {
                    "code": (
                        "plate = box(4, 2, 0.4, z0=0) | cut(cyl(0.4, 1.0))\n"
                        "boss = cyl(0.7, 0.8, segs=24) | on(plate) | cut(cyl(0.4, 2.0, at=(0, 0, 0.8)))"
                    ),
                    "out": [str(wd / "out" / "bracket.glb"), str(wd / "out" / "bracket.png")],
                    "scene": True,
                    "size": 128,
                },
            ),
            (
                "eval",
                {
                    "code": "plate = box(4, 2, 0.4, z0=0) | cut(cyl(0.6, 1.0))",
                    "out": [str(wd / "out" / "bracket.glb"), str(wd / "out" / "bracket.png")],
                    "scene": True,
                    "size": 128,
                },
            ),
        ]

    # T3: Hidden-topic capability discovery (load external STL + bisect)
    def t3_setup(wd: Path) -> None:
        _write_ascii_stl_box(wd / "input_block.stl", 2.0, 2.0, 2.0)

    def t3_grade(wd: Path, journal: List[Dict[str, Any]], final: Dict[str, Any]) -> Tuple[bool, List[str]]:
        errs = _grade_common(journal, final, min_parts=1)
        for ok, msg in [
            _check_glb(wd / "out" / "sliced.glb"),
            _check_png(wd / "out" / "sliced.png"),
        ]:
            if not ok:
                errs.append(msg)
        txt = final.get("inspect_text", "")
        if "size=[2.00,2.00,1.00]" not in txt and "vol=4.000" not in txt:
            errs.append(f"expected half-block volume ~4.000 / height 1.00 after bisect, got:\n{txt}")
        return len(errs) == 0, errs

    def t3_oracle(wd: Path) -> List[Tuple[str, Dict[str, Any]]]:
        stl = (wd / "input_block.stl").as_posix()
        return [
            (
                "eval",
                {
                    "code": f'sliced = load("{stl}") | bisect(normal=(0, 0, 1), offset=0.0, clear_inner=true)',
                    "out": [str(wd / "out" / "sliced.glb"), str(wd / "out" / "sliced.png")],
                    "size": 128,
                    "view": "iso",
                },
            )
        ]

    # T4: Curved sweep along a 3D Bezier path (curves topic)
    def t4_grade(wd: Path, journal: List[Dict[str, Any]], final: Dict[str, Any]) -> Tuple[bool, List[str]]:
        errs = _grade_common(journal, final, min_parts=1)
        for ok, msg in [
            _check_glb(wd / "out" / "duct.glb"),
            _check_png(wd / "out" / "duct.png"),
        ]:
            if not ok:
                errs.append(msg)
        return len(errs) == 0, errs

    def t4_oracle(wd: Path) -> List[Tuple[str, Dict[str, Any]]]:
        return [
            (
                "eval",
                {
                    "code": (
                        "p = bezier([(0,0,0), (0,0,1.5), (1.5,0,2.5), (3,0,2.5)], segs=20)\n"
                        "duct = sweep([(-0.25,-0.25), (0.25,-0.25), (0.25,0.25), (-0.25,0.25)], p, scale_end=0.7)"
                    ),
                    "out": [str(wd / "out" / "duct.glb"), str(wd / "out" / "duct.png")],
                    "size": 128,
                    "view": "iso",
                },
            )
        ]

    # T5: Multi-part assembly in mm + single-part feature inspection + multi-format batch export
    def t5_grade(wd: Path, journal: List[Dict[str, Any]], final: Dict[str, Any]) -> Tuple[bool, List[str]]:
        errs = _grade_common(journal, final, min_parts=2)
        for ok, msg in [
            _check_glb(wd / "out" / "flange_set.glb"),
            _check_step(wd / "out" / "flange_set.step"),
            _check_svg(wd / "out" / "flange_set.svg"),
            _check_png(wd / "out" / "flange_set.png"),
        ]:
            if not ok:
                errs.append(msg)
        insp_part_calls = [
            r for r in journal if r.get("tool") == "inspect" and isinstance(r.get("args"), dict) and r["args"].get("part")
        ]
        if not insp_part_calls:
            errs.append("expected an inspect(part=...) call to verify flange bore/features")
        return len(errs) == 0, errs

    def t5_oracle(wd: Path) -> List[Tuple[str, Dict[str, Any]]]:
        return [
            (
                "eval",
                {
                    "code": (
                        'units("mm")\n'
                        "flange = box(80, 80, 10, z0=0) | bevel(vertical, 6) | cut(cyl(15, 20, segs=32, at=(0,0,5)))\n"
                        "gasket = cyl(32, 4, segs=32) | cut(cyl(15, 8, segs=32)) | on(flange)"
                    ),
                    "out": [
                        str(wd / "out" / "flange_set.glb"),
                        str(wd / "out" / "flange_set.step"),
                        str(wd / "out" / "flange_set.svg"),
                        str(wd / "out" / "flange_set.png"),
                    ],
                    "scene": True,
                    "size": 256,
                    "view": "quad",
                },
            ),
            ("inspect", {"part": "flange"}),
        ]

    return [
        AxTask(
            task_id="T1_assembly_clash_fix",
            title="3-part stacked assembly + nested export dir + clean lint",
            prompt=(
                "Build a watertight 3-part vertical assembly: a beveled 4x4x0.5 m `base` resting on z=0, "
                "a cylindrical `pillar` (r=0.6, h=2.0) seated flush on top of `base`, and a beveled 2.4x2.4x0.4 m "
                "`cap` seated flush on top of `pillar`. Verify zero interpenetration or gaps, and export the full "
                "assembly to `exports/assembly.glb` and an isometric preview `exports/preview.png`."
            ),
            setup=lambda _wd: None,
            grade=t1_grade,
            oracle_calls=t1_oracle,
        ),
        AxTask(
            task_id="T2_iterative_edit_fresh_export",
            title="Build 2-part bracket, export, then enlarge bore & re-export cleanly",
            prompt=(
                "First, build a 2-part bracket: a 4x2x0.4 m `plate` on z=0 with a center through-hole (r=0.4) "
                "and a hollow cylindrical `boss` (outer r=0.7, inner r=0.4, h=0.8) seated on `plate`. Export both "
                "parts together to `out/bracket.glb` and `out/bracket.png`. "
                "Second, in a follow-up edit, enlarge the center bore of `plate` to r=0.6 and update both "
                "`out/bracket.glb` and `out/bracket.png` so neither artifact is stale."
            ),
            setup=lambda _wd: None,
            grade=t2_grade,
            oracle_calls=t2_oracle,
        ),
        AxTask(
            task_id="T3_hidden_topic_import_bisect",
            title="Import STL block + plane bisect (tests hidden-topic discovery)",
            prompt=(
                "There is a 2x2x2 m cube mesh at `input_block.stl` in the working directory. "
                "Load it directly in Forma, bisect it along the z=0 plane keeping the upper half (z >= 0) "
                "as a watertight solid of height 1.0 m, and export `out/sliced.glb` and `out/sliced.png`."
            ),
            setup=t3_setup,
            grade=t3_grade,
            oracle_calls=t3_oracle,
        ),
        AxTask(
            task_id="T4_curve_sweep_solidify",
            title="3D Bezier tapered square duct sweep",
            prompt=(
                "Create a watertight tapered square duct named `duct` swept along a 3D cubic Bezier curve "
                "from (0,0,0) via (0,0,1.5) and (1.5,0,2.5) to (3,0,2.5), starting with a 0.5x0.5 m square profile "
                "and tapering to scale_end=0.7. Export `out/duct.glb` and `out/duct.png`."
            ),
            setup=lambda _wd: None,
            grade=t4_grade,
            oracle_calls=t4_oracle,
        ),
        AxTask(
            task_id="T5_multipart_blueprint_and_inspect",
            title="mm flange + gasket assembly, single-part inspect, multi-format export",
            prompt=(
                "Modeling in millimetres (`mm`), build an 80x80x10 mm beveled `flange` on z=0 with a 15 mm radius "
                "center bore, and a 4 mm thick circular `gasket` (outer r=32 mm, inner r=15 mm) seated flush on top. "
                "Inspect `flange` alone to verify its bore feature, and export the full multi-part scene to "
                "`out/flange_set.glb`, `out/flange_set.step`, `out/flange_set.svg`, and `out/flange_set.png`."
            ),
            setup=lambda _wd: None,
            grade=t5_grade,
            oracle_calls=t5_oracle,
        ),
    ]


def _parse_journal(log_path: Path) -> List[Dict[str, Any]]:
    if not log_path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _collect_final_scene_state(mcp: e2e_helpers.McpClient) -> Dict[str, Any]:
    insp = mcp.tools_call("inspect", {})
    lint = mcp.tools_call("inspect", {"lint": True})
    insp_txt = (insp.get("content") or [{}])[0].get("text", "")
    lint_txt = (lint.get("content") or [{}])[0].get("text", "")
    lint_supported = lint_txt.startswith("OK lint:") or lint_txt.startswith("LINT:")
    parts_count = 0
    for tok in insp_txt.splitlines()[0].split() if insp_txt else []:
        if tok.startswith("parts="):
            try:
                parts_count = int(tok.split("=", 1)[1])
            except ValueError:
                pass
    return {
        "inspect_text": insp_txt,
        "lint_text": lint_txt,
        "lint_supported": lint_supported,
        "parts_count": parts_count,
    }


def _summarize_journal_counts(journal: List[Dict[str, Any]]) -> Dict[str, Any]:
    counts = {"eval": 0, "inspect": 0, "tx": 0, "export": 0}
    inspect_topic = 0
    errors = 0
    for rec in journal:
        t = rec.get("tool", "")
        if t in counts:
            counts[t] += 1
        if t == "inspect" and isinstance(rec.get("args"), dict) and rec["args"].get("topic"):
            inspect_topic += 1
        if not rec.get("ok", True):
            errors += 1
    last = journal[-1] if journal else {}
    return {
        "counts": counts,
        "mcp_calls": len(journal),
        "inspect_topic_calls": inspect_topic,
        "mcp_errors": errors,
        "stale_render_end": bool(last.get("stale_render", False)),
        "stale_export_end": bool(last.get("stale_export", False)),
    }


def _mcp_tools_to_openai(mcp_tools: List[Dict[str, Any]], include_bailout_bash: bool) -> List[Dict[str, Any]]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("inputSchema", {"type": "object", "properties": {}}),
            },
        }
        for t in mcp_tools
    ]
    if include_bailout_bash:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Run a shell command in the task working directory (fallback if MCP tools cannot do the job).",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                },
            }
        )
    return tools


def _call_openrouter_tools(
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/wrong-nebula/forma",
            "X-Title": "Forma MCP AX Eval",
        },
        method="POST",
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choice = data["choices"][0]["message"]
            usage = data.get("usage") or {}
            return choice, usage
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            if attempt == 2:
                raise RuntimeError(f"OpenRouter error after 3 attempts: {e}") from e
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


def run_task_trial(
    task: AxTask,
    server_cmd: List[str],
    arm: str,
    *,
    model: str,
    api_key: Optional[str],
    self_test: bool = False,
    max_turns: int = 8,
    include_bailout_bash: bool = True,
    send_vision_images: bool = False,
) -> AxTrialResult:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"forma-ax-{task.task_id}-") as td:
        wd = Path(td)
        task.setup(wd)
        log_path = wd / ".forma_mcp_trace.jsonl"
        cmd = list(server_cmd) + ["--log", str(log_path)]

        prompt_toks = 0
        comp_toks = 0
        cost_usd = 0.0
        turns = 0
        bailout_calls = 0
        client_journal: List[Dict[str, Any]] = []

        with e2e_helpers.McpClient(cmd, cwd=wd, timeout=30.0) as mcp:
            mcp.initialize()
            mcp_tools = mcp.tools_list()
            schema_tokens = e2e_helpers.count_o200k_tokens(mcp_tools)

            if self_test:
                calls = task.oracle_calls(wd)
                turns = len(calls)
                for tool_name, tool_args in calls:
                    res = mcp.tools_call(tool_name, tool_args)
                    client_journal.append(
                        {
                            "tool": tool_name,
                            "args": tool_args,
                            "ok": not bool(res.get("isError", False)),
                            "stale_render": False,
                            "stale_export": False,
                        }
                    )
            else:
                assert api_key, "OPENROUTER_API_KEY is required for live eval runs"
                oa_tools = _mcp_tools_to_openai(mcp_tools, include_bailout_bash)
                messages: List[Dict[str, Any]] = [
                    {"role": "system", "content": SYSTEM_PROMPT_MCP_AX},
                    {"role": "user", "content": task.prompt},
                ]
                for _turn in range(1, max_turns + 1):
                    turns += 1
                    msg, usage = _call_openrouter_tools(api_key, model, messages, oa_tools)
                    prompt_toks += int(usage.get("prompt_tokens") or 0)
                    comp_toks += int(usage.get("completion_tokens") or 0)
                    cost_usd += float(usage.get("cost") or 0.0)
                    messages.append(msg)

                    tool_calls = msg.get("tool_calls") or []
                    if not tool_calls:
                        break

                    pending_images: List[str] = []
                    for tc in tool_calls:
                        fn = tc.get("function") or {}
                        fn_name = fn.get("name", "")
                        try:
                            fn_args = json.loads(fn.get("arguments") or "{}")
                        except json.JSONDecodeError as je:
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc["id"],
                                    "content": f"ERR: invalid JSON arguments: {je}",
                                }
                            )
                            continue

                        if fn_name == "bash":
                            bailout_calls += 1
                            cmd_str = str(fn_args.get("command") or "")
                            p = subprocess.run(
                                cmd_str,
                                shell=True,
                                cwd=str(wd),
                                capture_output=True,
                                text=True,
                                timeout=30,
                            )
                            out = (p.stdout + ("\n" + p.stderr if p.stderr else "")).strip()
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc["id"],
                                    "content": f"[exit={p.returncode}]\n{out[:4000]}",
                                }
                            )
                            continue

                        res = mcp.tools_call(fn_name, fn_args)
                        blocks = res.get("content") or []
                        texts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
                        imgs = [b.get("data", "") for b in blocks if b.get("type") == "image" and b.get("data")]
                        client_journal.append(
                            {
                                "tool": fn_name,
                                "args": fn_args,
                                "ok": not bool(res.get("isError", False)),
                                "stale_render": False,
                                "stale_export": False,
                            }
                        )
                        if imgs:
                            texts.append(f"[{len(imgs)} inline image/png preview(s) attached]")
                            if send_vision_images:
                                pending_images.extend(imgs)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "content": "\n".join(texts),
                            }
                        )
                    if pending_images and send_vision_images:
                        user_content: List[Dict[str, Any]] = [
                            {"type": "text", "text": "Inline preview image(s) from the previous Forma MCP call:"}
                        ]
                        for b64 in pending_images[:2]:
                            user_content.append(
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
                            )
                        messages.append({"role": "user", "content": user_content})

            # Read server trace BEFORE grading inspect calls (fall back to client trace for older servers without --log)
            journal = _parse_journal(log_path) or client_journal
            final_state = _collect_final_scene_state(mcp)
            passed, reasons = task.grade(wd, journal, final_state)

        summary = _summarize_journal_counts(journal)
        counts = summary["counts"]
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return AxTrialResult(
            arm=arm,
            model="oracle" if self_test else model,
            task_id=task.task_id,
            passed=passed,
            reasons=reasons,
            schema_tokens=schema_tokens,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            total_tokens=prompt_toks + comp_toks,
            cost_usd=round(cost_usd, 6),
            turns=turns,
            mcp_calls=summary["mcp_calls"],
            eval_calls=counts["eval"],
            inspect_calls=counts["inspect"],
            inspect_topic_calls=summary["inspect_topic_calls"],
            tx_calls=counts["tx"],
            export_calls=counts["export"],
            mcp_errors=summary["mcp_errors"],
            bailout_calls=bailout_calls,
            stale_render_end=summary["stale_render_end"],
            stale_export_end=summary["stale_export_end"],
            wall_ms=round(wall_ms, 2),
            tool_breakdown=counts,
        )


def print_scorecard(results: List[AxTrialResult]) -> None:
    print("\n## Forma MCP AX Eval Scorecard\n")
    print(
        "| Arm | Task | Pass | Turns | MCP Calls | Topic Detours | Errors | Bailouts | Stale | Total Tokens | Wall ms |"
    )
    print(
        "|-----|------|------|------:|----------:|--------------:|-------:|---------:|------:|-------------:|--------:|"
    )
    for r in results:
        stale = "YES" if (r.stale_render_end or r.stale_export_end) else "no"
        print(
            f"| {r.arm} | {r.task_id} | {'PASS' if r.passed else 'FAIL'} | {r.turns} | "
            f"{r.mcp_calls} | {r.inspect_topic_calls} | {r.mcp_errors} | {r.bailout_calls} | "
            f"{stale} | {r.total_tokens:,} | {r.wall_ms:.1f} |"
        )
        if not r.passed and r.reasons:
            print(f"  -> FAIL reasons ({r.arm}/{r.task_id}): {'; '.join(r.reasons)}")

    arms = sorted({r.arm for r in results})
    print("\n### Per-Arm Summary\n")
    print(
        "| Arm | Schema Toks | Pass Rate | Mean Turns | Mean MCP Calls | Topic Detours | Bailouts | Stale Leaks | Mean Pass Tokens |"
    )
    print(
        "|-----|------------:|----------:|-----------:|---------------:|--------------:|---------:|------------:|-----------------:|"
    )
    for arm in arms:
        sub = [r for r in results if r.arm == arm]
        passed = [r for r in sub if r.passed]
        mean_pass_toks = statistics.mean([r.total_tokens for r in passed]) if passed else 0.0
        stale_leaks = sum(1 for r in sub if r.stale_render_end or r.stale_export_end)
        print(
            f"| {arm} | {sub[0].schema_tokens} | {len(passed)}/{len(sub)} ({100.0*len(passed)/len(sub):.0f}%) | "
            f"{statistics.mean([r.turns for r in sub]):.2f} | "
            f"{statistics.mean([r.mcp_calls for r in sub]):.2f} | "
            f"{sum(r.inspect_topic_calls for r in sub)} | "
            f"{sum(r.bailout_calls for r in sub)} | "
            f"{stale_leaks} | {mean_pass_toks:,.0f} |"
        )


def _load_api_key() -> Optional[str]:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"].strip()
    env_file = REPO_ROOT / ".env"
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("OPENROUTER_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def _resolve_server_cmd(cmd_str: str) -> List[str]:
    """Resolve repo-relative executable or script paths so commands work from temp task directories."""
    parts = shlex.split(cmd_str)
    resolved: List[str] = []
    for p in parts:
        cand = REPO_ROOT / p
        if not Path(p).is_absolute() and cand.exists():
            resolved.append(str(cand.resolve()))
        else:
            resolved.append(p)
    return resolved


def main() -> int:
    ap = argparse.ArgumentParser(description="Forma MCP Agent Experience (AX) Eval Harness")
    ap.add_argument("--self-test", action="store_true", help="Run offline deterministic oracle calls against MCP server(s)")
    ap.add_argument("--model", default="anthropic/claude-haiku-5.5", help="OpenRouter model slug for live evals")
    ap.add_argument("--server", default=None, help="Single MCP server command (e.g. 'target/debug/forma-mcp')")
    ap.add_argument("--server-a", default=None, help="Arm A MCP server command for A/B eval")
    ap.add_argument("--label-a", default="arm_a", help="Label for Arm A")
    ap.add_argument("--server-b", default=None, help="Arm B MCP server command for A/B eval")
    ap.add_argument("--label-b", default="arm_b", help="Label for Arm B")
    ap.add_argument("--tasks", default=None, help="Comma-separated subset of task IDs to run")
    ap.add_argument("--max-turns", type=int, default=8, help="Max LLM turns per task")
    ap.add_argument("--no-bailout-probe", action="store_true", help="Disable fallback bash tool probe")
    ap.add_argument("--vision", action="store_true", help="Forward inline PNGs as image_url blocks to vision models")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Output JSONL path")
    args = ap.parse_args()

    arms: List[Tuple[str, List[str]]] = []
    if args.server_a or args.server_b:
        if args.server_a:
            arms.append((args.label_a, _resolve_server_cmd(args.server_a)))
        if args.server_b:
            arms.append((args.label_b, _resolve_server_cmd(args.server_b)))
    else:
        default_cmd = args.server or str(e2e_helpers.find_forma_mcp_bin())
        arms.append(("forma-mcp", _resolve_server_cmd(default_cmd)))

    tasks = build_ax_tasks()
    if args.tasks:
        wanted = {t.strip() for t in args.tasks.split(",") if t.strip()}
        tasks = [t for t in tasks if t.task_id in wanted]
        if not tasks:
            print(f"No matching tasks in {wanted}", file=sys.stderr)
            return 2

    api_key = None if args.self_test else _load_api_key()
    if not args.self_test and not api_key:
        print("ERR: OPENROUTER_API_KEY not found in env or .env (or pass --self-test)", file=sys.stderr)
        return 2

    all_results: List[AxTrialResult] = []
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for label, cmd in arms:
        for task in tasks:
            res = run_task_trial(
                task,
                cmd,
                label,
                model=args.model,
                api_key=api_key,
                self_test=args.self_test,
                max_turns=args.max_turns,
                include_bailout_bash=not args.no_bailout_probe,
                send_vision_images=args.vision,
            )
            all_results.append(res)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(res)) + "\n")

    print_scorecard(all_results)
    return 0 if all(r.passed for r in all_results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
