"""Extended Benchmark Matrix: 12 recent (late-2026) models across 10 labs + Reasoning-Effort Sweep.

Subcommands:
  python3 eval_matrix.py cross_lab        # 8 new late-2026 models x 6 tasks x (bpy vs Forma-Pipe) at low reasoning
  python3 eval_matrix.py reasoning_sweep  # 4 diverse models x {none, low, medium, high} x 6 tasks x (bpy vs Forma-Pipe)
  python3 eval_matrix.py report           # Print full cross-lab (12 models, 10 labs) & reasoning-Pareto tables

Resource-safe design:
  - max_workers=3 HTTP threads
  - Serialized Blender execution via BLENDER_LOCK (<= 1 Blender process / ~220 MB RAM at a time)
  - Incremental JSONL checkpointing in bench/results/matrix_trials.jsonl (keyed by backend, model, level, task_id)
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from eval_ablation import FORMA_BIN, classify_forma_failure, extract_code, get_system_prompt, run_forma
from eval_baseline import (
    BLENDER_LOCK,
    SYSTEM_PROMPT_BPY,
    classify_failure as classify_bpy_failure,
    count_toks,
    extract_python,
    load_api_key,
    run_bpy_script,
)
from tasks import REF_DIR, TASK_BY_ID, TaskSpec
from verify import VerifyResult, verify_mesh

RESULTS_DIR = Path(__file__).resolve().parent / "results"
CKPT_FILE = RESULTS_DIR / "matrix_trials.jsonl"
WRITE_LOCK = threading.Lock()

# 6 representative tasks spanning all 3 modeling categories (including the 2 hardest Turn-1 bpy tasks)
SUITE_6 = [
    "flange_plate",      # boolean: 5-hole plate
    "pipe_tee",          # boolean: hollow intersecting pipes
    "beveled_enclosure", # assembly: vertical bevel + hollow shell
    "hex_nut",           # assembly: 6-gon prism + rim bevel + bore
    "subdiv_mug",        # organic: hollow cup + arc handle
    "pedestal_bowl",     # organic: smooth revolved flared bowl
]

# 8 brand-new late-2026 models across 6 additional labs + mid/small tiers of Anthropic/Google/OpenAI
NEW_CROSS_LAB_MODELS = [
    "anthropic/claude-haiku-5.5",
    "google/gemini-4-hydrogen",
    "openai/gpt-6.2-sol",
    "qwen/qwen4-max",
    "z-ai/glm-5.4",
    "deepseek/deepseek-v4.1-flash-1017",
    "x-ai/grok-4.7",
    "mistralai/mistral-large-4-0",
]

# Original 4 models (already evaluated on all 12 tasks at low/off reasoning)
ORIG_4_MODELS = [
    "anthropic/claude-opus-5.5",
    "google/gemini-4-neon",
    "openai/gpt-6.2-astra",
    "tencent/hy4-flash",
]

# Reasoning sweep matrix: (model, levels_supported)
REASONING_SWEEP = [
    ("anthropic/claude-haiku-5.5", ["none", "low", "medium", "high"]),
    ("openai/gpt-6.2-sol", ["low", "medium", "high"]),
    ("google/gemini-4-hydrogen", ["low", "medium", "high"]),
    ("qwen/qwen4-max", ["none", "low", "medium", "high"]),
]


def reasoning_config(level: str) -> Tuple[Dict[str, Any], int]:
    """Return (openrouter_reasoning_obj, max_tokens) calibrated so reasoning never starves output."""
    if level == "none":
        return {"enabled": False}, 2400
    if level == "low":
        return {"effort": "low"}, 3600
    if level == "medium":
        return {"effort": "medium"}, 6144
    if level == "high":
        return {"effort": "high"}, 10240
    raise ValueError(f"unknown reasoning level: {level}")


def call_openrouter_level(
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    level: str,
    temperature: float = 0.0,
) -> Tuple[str, Dict[str, Any]]:
    rcfg, max_tokens = reasoning_config(level)
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning": rcfg,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/wrong-nebula/forma",
            "X-Title": "forma-3d-matrix",
        },
        method="POST",
    )
    last_err = None
    for attempt in range(2):
        try:
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=90) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            dt = (time.perf_counter() - t0) * 1000
            if "error" in raw:
                raise RuntimeError(f"OpenRouter error: {raw['error']}")
            msg = raw["choices"][0]["message"]
            content = msg.get("content") or ""
            usage = raw.get("usage") or {}
            usage["api_latency_ms"] = round(dt, 1)
            return content, usage
        except Exception as e:
            last_err = e
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"OpenRouter failed ({model}/{level}): {last_err}")


def run_trial(
    api_key: str,
    backend: str,  # "bpy" | "pipe"
    model: str,
    level: str,
    task: TaskSpec,
    sys_prompt: str,
    max_turns: int = 3,
) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": task.prompt},
    ]
    turns_log: List[Dict[str, Any]] = []
    tot_prompt = 0
    tot_comp = 0
    tot_reason = 0
    tot_api = 0
    tot_cost = 0.0
    passed_turn: Optional[int] = None
    last_vr: Optional[VerifyResult] = None
    last_fail = "unknown"

    with tempfile.TemporaryDirectory() as td:
        for turn in range(1, max_turns + 1):
            out_glb = Path(td) / f"{task.id}_t{turn}.glb"
            reply, usage = call_openrouter_level(api_key, model, messages, level)
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            tt = int(usage.get("total_tokens") or (pt + ct))
            rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            cost = float(usage.get("cost") or 0.0)
            tot_prompt += pt
            tot_comp += ct
            tot_reason += rt
            tot_api += tt
            tot_cost += cost

            if backend == "bpy":
                code = extract_python(reply)
                exec_ok, diag, exec_ms = run_bpy_script(code, out_glb)
                vr = verify_mesh(out_glb, REF_DIR / f"{task.id}.glb", expected_bbox=task.expected_bbox) if exec_ok else None
                fail_cat = classify_bpy_failure(exec_ok, diag, vr)
            else:
                code = extract_code(reply)
                exec_ok, diag, exec_ms = run_forma("pipe", code, out_glb)
                vr = verify_mesh(out_glb, REF_DIR / f"{task.id}.glb", expected_bbox=task.expected_bbox) if exec_ok else None
                fail_cat = classify_forma_failure(exec_ok, diag, vr)

            last_fail = fail_cat
            last_vr = vr
            turns_log.append({
                "turn": turn,
                "usage": usage,
                "reasoning_tokens": rt,
                "code_tiktokens": count_toks(code),
                "exec_ok": exec_ok,
                "exec_ms": round(exec_ms, 2),
                "failure_category": fail_cat,
                "verify": asdict(vr) if vr else None,
            })

            if vr and vr.passed:
                passed_turn = turn
                break

            messages.append({"role": "assistant", "content": reply})
            if backend == "bpy":
                if not exec_ok:
                    fb = f"Blender error or missing GLB:\n{diag[-900:]}\nFix and output ONLY the corrected ```python``` block."
                else:
                    assert vr is not None
                    fb = (
                        f"Mesh failed checks ({', '.join(vr.fail_reasons)}): watertight={vr.watertight}, "
                        f"NM={vr.non_manifold_edges}, bbox=({[round(x,3) for x in vr.bbox_min]}..{[round(x,3) for x in vr.bbox_max]}), "
                        f"vol={vr.volume:.3f}. Fix and output ONLY the corrected ```python``` block."
                    )
            else:
                if not exec_ok:
                    fb = f"Forma error (rolled back):\n{diag}\nFix and output ONLY the corrected ```pipe``` block."
                else:
                    assert vr is not None
                    fb = (
                        f"Forma state:\n{diag}\nFailed target check: {', '.join(vr.fail_reasons)}. "
                        f"Fix and output ONLY the corrected ```pipe``` block."
                    )
            messages.append({"role": "user", "content": fb})

    return {
        "backend": backend,
        "model": model,
        "level": level,
        "task_id": task.id,
        "passed": passed_turn is not None,
        "pass_at_1": passed_turn == 1,
        "passed_turn": passed_turn,
        "turns_used": len(turns_log),
        "total_api_prompt_tokens": tot_prompt,
        "total_api_completion_tokens": tot_comp,
        "total_reasoning_tokens": tot_reason,
        "total_api_tokens": tot_api,
        "total_cost_usd": round(tot_cost, 6),
        "code_tiktokens": sum(t["code_tiktokens"] for t in turns_log),
        "final_failure_category": last_fail,
        "final_verify": asdict(last_vr) if last_vr else None,
        "turns": turns_log,
    }


def load_cache() -> Dict[Tuple[str, str, str, str], Dict[str, Any]]:
    done: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    if CKPT_FILE.exists():
        for ln in CKPT_FILE.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[(r["backend"], r["model"], r["level"], r["task_id"])] = r
    return done


def execute_jobs(jobs: List[Tuple[str, str, str, str]]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    api_key = load_api_key()
    done = load_cache()
    pipe_prompt = get_system_prompt("pipe")

    pending = [j for j in jobs if j not in done]
    print(f"Matrix runner: {len(jobs) - len(pending)} cached, {len(pending)} to run (max_workers=2, serialized Blender)", flush=True)
    if not pending:
        return

    completed = 0
    t0 = time.perf_counter()

    def worker(job: Tuple[str, str, str, str]) -> Dict[str, Any]:
        backend, model, level, tid = job
        sp = SYSTEM_PROMPT_BPY if backend == "bpy" else pipe_prompt
        return run_trial(api_key, backend, model, level, TASK_BY_ID[tid], sp)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(worker, j): j for j in pending}
        for fut in concurrent.futures.as_completed(futs):
            b, m, lv, tid = futs[fut]
            try:
                res = fut.result()
                with WRITE_LOCK:
                    completed += 1
                    with CKPT_FILE.open("a") as f:
                        f.write(json.dumps(res) + "\n")
                st = f"PASS(t{res['passed_turn']})" if res["passed"] else f"FAIL({res['final_failure_category']})"
                iou = res["final_verify"]["volumetric_iou"] if res["final_verify"] else 0.0
                print(
                    f"[{completed:3d}/{len(pending):3d}] {b:4s} {lv:6s} {m:34s} {tid:17s} {st:30s} "
                    f"api={res['total_api_tokens']:5d} rsn={res['total_reasoning_tokens']:4d} code={res['code_tiktokens']:4d} IoU={iou:.3f}",
                    flush=True,
                )
            except Exception as e:
                print(f"[ERR] {b}/{lv}/{m}/{tid}: {e}", flush=True)

    print(f"Finished {completed}/{len(pending)} jobs in {time.perf_counter() - t0:.1f}s", flush=True)


def load_all_combined() -> Dict[Tuple[str, str, str, str], Dict[str, Any]]:
    """Combine matrix_trials.jsonl with the earlier baseline_bpy.json & ablation_pipe.json on SUITE_6."""
    combined = load_cache()
    for fname, backend in [("baseline_bpy.json", "bpy"), ("ablation_pipe.json", "pipe")]:
        p = RESULTS_DIR / fname
        if not p.exists():
            continue
        for r in json.loads(p.read_text())["trials"]:
            if r["task_id"] not in SUITE_6:
                continue
            lv = "none" if "hy4" in r["model"] else "low"
            key = (backend, r["model"], lv, r["task_id"])
            if key not in combined:
                rt = sum(int((t.get("usage", {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0) for t in r["turns"])
                cost = sum(float(t.get("usage", {}).get("cost") or 0.0) for t in r["turns"])
                combined[key] = {
                    "backend": backend,
                    "model": r["model"],
                    "level": lv,
                    "task_id": r["task_id"],
                    "passed": r["passed"],
                    "pass_at_1": r["pass_at_1"],
                    "passed_turn": r["passed_turn"],
                    "turns_used": r["turns_used"],
                    "total_api_prompt_tokens": r["total_api_prompt_tokens"],
                    "total_api_completion_tokens": r["total_api_completion_tokens"],
                    "total_reasoning_tokens": rt,
                    "total_api_tokens": r["total_api_tokens"],
                    "total_cost_usd": round(cost, 6),
                    "code_tiktokens": sum(t["code_tiktokens"] for t in r["turns"]),
                    "final_failure_category": r["final_failure_category"],
                    "final_verify": r["final_verify"],
                    "turns": r["turns"],
                }
    return combined


def print_report() -> None:
    all_data = load_all_combined()

    def stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        p1 = sum(1 for r in rows if r["pass_at_1"])
        p3 = sum(1 for r in rows if r["passed"])
        tot_api = sum(r["total_api_tokens"] for r in rows)
        tot_comp = sum(r["total_api_completion_tokens"] for r in rows)
        tot_rsn = sum(r["total_reasoning_tokens"] for r in rows)
        tot_cost = sum(r.get("total_cost_usd", 0.0) for r in rows)
        code_med = int(statistics.median(r["code_tiktokens"] for r in rows))
        iou = sum((r["final_verify"]["volumetric_iou"] if r["final_verify"] else 0.0) for r in rows) / n
        execs = [t["exec_ms"] for r in rows for t in r.get("turns", []) if t.get("exec_ok")]
        med_ms = statistics.median(execs) if execs else 0.0
        return {
            "n": n, "p1": p1, "p3": p3, "api_sum": tot_api, "api_mean": tot_api / n,
            "comp_sum": tot_comp, "rsn_sum": tot_rsn, "cost": tot_cost,
            "code_med": code_med, "iou": iou, "med_ms": med_ms,
        }

    print("\n================ CROSS-LAB GENERALIZATION (12 RECENT MODELS, 10 LABS, 6 TASKS) ================")
    print(f"{'Model':34s} {'Lv':4s} | {'bpy P1/P3':9s} {'bpyAPI':>7s} {'bpyCmp':>7s} {'bpyIoU':>6s} | {'frm P1/P3':9s} {'frmAPI':>7s} {'frmCmp':>7s} {'frmIoU':>6s} | {'APIx':>5s} {'Cmpx':>5s}")
    all_models = ORIG_4_MODELS + NEW_CROSS_LAB_MODELS
    tot_bpy_rows, tot_pipe_rows = [], []
    for m in all_models:
        lv = "none" if "hy4" in m else "low"
        rb = [all_data[("bpy", m, lv, t)] for t in SUITE_6 if ("bpy", m, lv, t) in all_data]
        rp = [all_data[("pipe", m, lv, t)] for t in SUITE_6 if ("pipe", m, lv, t) in all_data]
        if not rb and not rp:
            continue
        tot_bpy_rows.extend(rb)
        tot_pipe_rows.extend(rp)
        sb, sp = stats(rb), stats(rp)
        ax = sb["api_sum"] / max(1, sp["api_sum"]) if sb["n"] and sp["n"] else 0
        cx = sb["comp_sum"] / max(1, sp["comp_sum"]) if sb["n"] and sp["n"] else 0
        print(
            f"{m:34s} {lv:4s} | {sb.get('p1',0)}/{sb.get('p3',0)}/{sb['n']:<4d} {sb.get('api_sum',0):7d} {sb.get('comp_sum',0):7d} {sb.get('iou',0):6.3f} | "
            f"{sp.get('p1',0)}/{sp.get('p3',0)}/{sp['n']:<4d} {sp.get('api_sum',0):7d} {sp.get('comp_sum',0):7d} {sp.get('iou',0):6.3f} | {ax:4.2f}x {cx:4.2f}x"
        )
    if tot_bpy_rows and tot_pipe_rows:
        sb, sp = stats(tot_bpy_rows), stats(tot_pipe_rows)
        print("-" * 124)
        print(
            f"{'AGGREGATE ('+str(sb['n'])+' trials)':34s} {'all':4s} | {sb['p1']:2d}/{sb['p3']:2d}/{sb['n']:<3d} {sb['api_sum']:7d} {sb['comp_sum']:7d} {sb['iou']:6.3f} | "
            f"{sp['p1']:2d}/{sp['p3']:2d}/{sp['n']:<3d} {sp['api_sum']:7d} {sp['comp_sum']:7d} {sp['iou']:6.3f} | {sb['api_sum']/sp['api_sum']:4.2f}x {sb['comp_sum']/sp['comp_sum']:4.2f}x"
        )

    print("\n================ REASONING-EFFORT SWEEP (none / low / medium / high, 6 TASKS) ================")
    print(f"{'Model':28s} {'Level':6s} | {'bpy P1/P3':9s} {'bpyAPI':>7s} {'bpyRsn':>7s} {'bpyIoU':>6s} | {'frm P1/P3':9s} {'frmAPI':>7s} {'frmRsn':>7s} {'frmIoU':>6s} | {'APIx':>5s} {'Cmpx':>5s}")
    for m, levels in REASONING_SWEEP:
        for lv in levels:
            rb = [all_data[("bpy", m, lv, t)] for t in SUITE_6 if ("bpy", m, lv, t) in all_data]
            rp = [all_data[("pipe", m, lv, t)] for t in SUITE_6 if ("pipe", m, lv, t) in all_data]
            if not rb and not rp:
                continue
            sb, sp = stats(rb), stats(rp)
            ax = sb["api_sum"] / max(1, sp["api_sum"]) if sb["n"] and sp["n"] else 0
            cx = sb["comp_sum"] / max(1, sp["comp_sum"]) if sb["n"] and sp["n"] else 0
            print(
                f"{m:28s} {lv:6s} | {sb.get('p1',0)}/{sb.get('p3',0)}/{sb['n']:<4d} {sb.get('api_sum',0):7d} {sb.get('rsn_sum',0):7d} {sb.get('iou',0):6.3f} | "
                f"{sp.get('p1',0)}/{sp.get('p3',0)}/{sp['n']:<4d} {sp.get('api_sum',0):7d} {sp.get('rsn_sum',0):7d} {sp.get('iou',0):6.3f} | {ax:4.2f}x {cx:4.2f}x"
            )


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "cross_lab":
        jobs = [
            (backend, m, "low", tid)
            for m in NEW_CROSS_LAB_MODELS
            for backend in ("bpy", "pipe")
            for tid in SUITE_6
        ]
        execute_jobs(jobs)
        print_report()
    elif cmd == "reasoning_sweep":
        jobs = [
            (backend, m, lv, tid)
            for m, levels in REASONING_SWEEP
            for lv in levels
            for backend in ("bpy", "pipe")
            for tid in SUITE_6
        ]
        execute_jobs(jobs)
        print_report()
    elif cmd == "report":
        print_report()
    else:
        print("Usage: eval_matrix.py [cross_lab|reasoning_sweep|report]")
        sys.exit(2)


if __name__ == "__main__":
    main()
