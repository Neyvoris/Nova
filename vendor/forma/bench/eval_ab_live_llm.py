#!/usr/bin/env python3
"""Paired Live LLM A/B Sweep: `main` SPEC_PIPE (485t) vs `feat/sagent-mcp-ergonomics` SPEC_PIPE (395t, <800t MCP schema).

Runs the exact 6 `SUITE_6` tasks from `eval_matrix.py` + all 5 `COMPLEX_TASKS` from `eval_complex_abc.py`
(11 tasks x 3 diverse models x 2 arms = 66 live trials) via OpenRouter, graded identically by
`bench/verify.py` (`trimesh` + `scipy` Volumetric IoU, Chamfer, Hausdorff-99, watertightness).
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

WT_ROOT = Path(__file__).resolve().parent.parent
MAIN_ROOT = WT_ROOT.parent.parent if WT_ROOT.parent.name == ".worktrees" else WT_ROOT

sys.path.insert(0, str(MAIN_ROOT / "bench"))
from eval_ablation import extract_code
from eval_complex_abc import COMPLEX_TASKS
from eval_matrix import SUITE_6, call_openrouter_level
from tasks import TASK_BY_ID
from verify import VerifyResult, verify_mesh

REF_STD_DIR = MAIN_ROOT / "bench/ref_meshes"
REF_COMPLEX_DIR = MAIN_ROOT / "bench/ref_complex"
BIN_MAIN = MAIN_ROOT / "target/release/forma"
BIN_NEW = WT_ROOT / "target/release/forma"

MODELS = [
    "google/gemini-4-neon",
    "anthropic/claude-haiku-5.5",
    "openai/gpt-6.2-sol",
]

PRINT_LOCK = threading.Lock()


def get_spec(bin_path: Path) -> str:
    return subprocess.run([str(bin_path), "spec"], capture_output=True, text=True, check=True).stdout.strip()


def make_sys_prompt(spec: str) -> str:
    return (
        "You are a precision 3D CAD modeling engine. Output ONLY a single fenced ```pipe``` code block "
        "(no prose outside the block) producing a single watertight manifold solid matching every "
        "exact dimension in the user prompt.\n\n"
        f"{spec}"
    )


def run_forma_bin(bin_path: Path, code: str, out_glb: Path) -> Tuple[bool, str, float]:
    t0 = time.perf_counter()
    p = subprocess.run(
        [str(bin_path), "eval", "--strict", "--out", str(out_glb)],
        input=code,
        capture_output=True,
        text=True,
        timeout=60,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    ok = p.returncode == 0 and out_glb.exists() and out_glb.stat().st_size > 100
    diag = (p.stdout if ok else (p.stderr or p.stdout)).strip()
    return ok, diag, ms


def run_single_trial(
    api_key: str,
    arm: str,
    bin_path: Path,
    sys_prompt: str,
    model: str,
    suite: str,
    task_id: str,
    prompt: str,
    ref_glb: Path,
    expected_bbox: Tuple[float, float, float],
    iou_threshold: float,
    max_turns: int = 3,
) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": prompt},
    ]
    tot_prompt = 0
    tot_comp = 0
    tot_cost = 0.0
    passed_turn: Optional[int] = None
    last_vr: Optional[VerifyResult] = None
    turns_used = 0
    err_msg = None

    with tempfile.TemporaryDirectory() as td:
        for turn in range(1, max_turns + 1):
            turns_used = turn
            out_glb = Path(td) / f"{task_id}_t{turn}.glb"
            try:
                reply, usage = call_openrouter_level(api_key, model, messages, "low", temperature=0.0)
            except Exception as e:
                err_msg = str(e)
                break
            tot_prompt += int(usage.get("prompt_tokens") or 0)
            tot_comp += int(usage.get("completion_tokens") or 0)
            tot_cost += float(usage.get("cost") or 0.0)

            code = extract_code(reply)
            exec_ok, diag, _ = run_forma_bin(bin_path, code, out_glb)
            vr = (
                verify_mesh(out_glb, ref_glb, expected_bbox=expected_bbox, check_blender=False)
                if exec_ok
                else None
            )
            last_vr = vr
            passed = bool(
                vr
                and vr.watertight
                and vr.non_manifold_edges == 0
                and vr.volumetric_iou >= iou_threshold
                and vr.passed
            )
            if passed:
                passed_turn = turn
                break

            messages.append({"role": "assistant", "content": reply})
            if not exec_ok:
                fb = f"Forma error (rolled back):\n{diag}\nFix and output ONLY the corrected ```pipe``` block."
            else:
                assert vr is not None
                fb = (
                    f"Forma state:\n{diag}\nFailed target check: {', '.join(vr.fail_reasons)} "
                    f"(IoU={vr.volumetric_iou:.3f}). Fix and output ONLY the corrected ```pipe``` block."
                )
            messages.append({"role": "user", "content": fb})

    iou = last_vr.volumetric_iou if last_vr else 0.0
    chamfer = last_vr.chamfer if last_vr else 1.0
    wt = bool(last_vr and last_vr.watertight and last_vr.non_manifold_edges == 0)
    res = {
        "arm": arm,
        "model": model,
        "suite": suite,
        "task_id": task_id,
        "passed": passed_turn is not None,
        "pass_at_1": passed_turn == 1,
        "passed_turn": passed_turn,
        "turns_used": turns_used,
        "watertight": wt,
        "iou": round(iou, 4),
        "chamfer": round(chamfer, 5),
        "prompt_tokens": tot_prompt,
        "completion_tokens": tot_comp,
        "cost_usd": round(tot_cost, 6),
        "api_error": err_msg,
    }
    with PRINT_LOCK:
        st = f"PASS@t{passed_turn}" if passed_turn else ("API_ERR" if err_msg else "FAIL")
        print(
            f"  [{arm:4s}] {model:<28} {suite:<7} {task_id:<20} "
            f"{st:<8} IoU={iou:.3f} WT={int(wt)} ptok={tot_prompt}",
            flush=True,
        )
    return res


def main() -> None:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY env var required")

    spec_main = get_spec(BIN_MAIN)
    spec_new = get_spec(BIN_NEW)
    sys_main = make_sys_prompt(spec_main)
    sys_new = make_sys_prompt(spec_new)

    jobs = []
    for model in MODELS:
        for tid in SUITE_6:
            t = TASK_BY_ID[tid]
            for arm, bpath, sp in [("main", BIN_MAIN, sys_main), ("new", BIN_NEW, sys_new)]:
                jobs.append((arm, bpath, sp, model, "suite6", tid, t.prompt, REF_STD_DIR / f"{tid}.glb", t.expected_bbox, 0.85))
        for ct in COMPLEX_TASKS:
            for arm, bpath, sp in [("main", BIN_MAIN, sys_main), ("new", BIN_NEW, sys_new)]:
                jobs.append((arm, bpath, sp, model, "complex", ct.id, ct.prompt, REF_COMPLEX_DIR / f"{ct.id}.glb", ct.expected_bbox, ct.iou_threshold))

    print(f"Launching {len(jobs)} live LLM trials ({len(MODELS)} models x {len(SUITE_6)+len(COMPLEX_TASKS)} tasks x 2 arms)...\n", flush=True)
    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(run_single_trial, api_key, *j) for j in jobs]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())

    elapsed = round(time.perf_counter() - t0, 1)

    def agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {}
        n = len(rows)
        p1 = sum(1 for r in rows if r["pass_at_1"])
        p3 = sum(1 for r in rows if r["passed"])
        wt = sum(1 for r in rows if r["watertight"])
        ious = [r["iou"] for r in rows]
        pass_ious = [r["iou"] for r in rows if r["passed"]]
        return {
            "n": n,
            "pass_at_1": f"{p1}/{n} ({p1/n*100:.1f}%)",
            "pass_at_3": f"{p3}/{n} ({p3/n*100:.1f}%)",
            "watertight": f"{wt}/{n} ({wt/n*100:.1f}%)",
            "mean_iou": round(statistics.mean(ious), 4),
            "median_iou": round(statistics.median(ious), 4),
            "passing_mean_iou": round(statistics.mean(pass_ious), 4) if pass_ious else 0.0,
            "mean_turns": round(statistics.mean(r["turns_used"] for r in rows), 2),
            "total_prompt_tokens": sum(r["prompt_tokens"] for r in rows),
            "total_cost_usd": round(sum(r["cost_usd"] for r in rows), 4),
        }

    summary = {
        "elapsed_s": elapsed,
        "overall": {arm: agg([r for r in results if r["arm"] == arm]) for arm in ("main", "new")},
        "by_suite": {
            suite: {arm: agg([r for r in results if r["suite"] == suite and r["arm"] == arm]) for arm in ("main", "new")}
            for suite in ("suite6", "complex")
        },
        "by_model": {
            m: {arm: agg([r for r in results if r["model"] == m and r["arm"] == arm]) for arm in ("main", "new")}
            for m in MODELS
        },
        "hex_nut_and_subdiv_mug": {
            tid: {
                arm: [
                    {"model": r["model"], "pass_at_1": r["pass_at_1"], "passed": r["passed"], "iou": r["iou"]}
                    for r in sorted(results, key=lambda x: x["model"])
                    if r["task_id"] == tid and r["arm"] == arm
                ]
                for arm in ("main", "new")
            }
            for tid in ("hex_nut", "subdiv_mug")
        },
    }

    out_path = WT_ROOT / "bench/results/live_llm_ab_sweep.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "trials": results}, indent=2) + "\n")
    print("\n================ LIVE LLM A/B SUMMARY ================")
    print(json.dumps(summary, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
