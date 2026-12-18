"""Phase 2.4 Language Ablation: Forma-Pipe (Candidate A) vs Forma-DSL (Candidate B) vs bpy baseline.

Runs all 4 OpenRouter model families on the identical 12 modeling tasks using the compiled native
`forma` CLI binary, records exact API token usage (including the <500-tok system spec, outputs,
compact Forma feedback, and any repair turns), independent trimesh/scipy verification metrics,
and computes the Pareto frontier comparison against `baseline_bpy.json`.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from eval_baseline import MODELS, call_openrouter, count_toks, load_api_key
from tasks import REF_DIR, TASKS, TaskSpec
from verify import VerifyResult, verify_mesh

FORMA_BIN = str(Path(__file__).resolve().parent.parent / "target/release/forma")
WRITE_LOCK = threading.Lock()


def get_system_prompt(dialect: str) -> str:
    spec = subprocess.run(
        [FORMA_BIN, "spec", "--dialect", dialect],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return (
        f"You are a 3D modeling agent using the `{dialect}` notation below.\n"
        f"{spec}\n"
        f"Output ONLY a single fenced code block ```{dialect} ... ``` with no prose outside it."
    )


def extract_code(text: str) -> str:
    m = re.search(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return text.strip()


def run_forma(dialect: str, code: str, out_path: Path) -> Tuple[bool, str, float]:
    t0 = time.perf_counter()
    try:
        r = subprocess.run(
            [FORMA_BIN, "eval", "--dialect", dialect, "--out", str(out_path)],
            input=code,
            capture_output=True,
            text=True,
            timeout=15,
        )
        dt = (time.perf_counter() - t0) * 1000
        ok = r.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0
        out = (r.stdout or "").strip()
        err = (r.stderr or "").strip()
        diag = out if ok else (err or out or "unknown forma error")
        return ok, diag, dt
    except subprocess.TimeoutExpired:
        return False, "ERR: forma execution timed out after 15s", 15000.0


def classify_forma_failure(exec_ok: bool, diag: str, vr: Optional[VerifyResult]) -> str:
    if not exec_ok:
        d = diag.lower()
        if "unknown " in d or "expected " in d or "unexpected " in d or "missing " in d:
            return "dsl_syntax_or_ood_error"
        return "kernel_runtime_error"
    assert vr is not None
    if vr.passed:
        return "passed"
    if not vr.valid_load:
        return "invalid_glb_load"
    if not vr.watertight or vr.non_manifold_edges > 0:
        return "boolean_or_topology_non_manifold"
    if vr.bbox_err > 0.15:
        return "coordinate_or_bbox_error"
    return "geometry_mismatch_low_iou"


def run_one_trial(
    api_key: str,
    model: str,
    dialect: str,
    sys_prompt: str,
    task: TaskSpec,
    max_turns: int = 3,
) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": task.prompt},
    ]
    turns_log: List[Dict[str, Any]] = []
    tot_prompt_tok = 0
    tot_comp_tok = 0
    tot_api_tok = 0
    tot_tiktoken = count_toks(sys_prompt) + count_toks(task.prompt)
    passed_turn: Optional[int] = None
    last_vr: Optional[VerifyResult] = None
    last_failure = "unknown"

    with tempfile.TemporaryDirectory() as td:
        for turn in range(1, max_turns + 1):
            out_glb = Path(td) / f"{task.id}_t{turn}.glb"
            reply, usage = call_openrouter(api_key, model, messages, max_tokens=2048)
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            tt = int(usage.get("total_tokens") or (pt + ct))
            tot_prompt_tok += pt
            tot_comp_tok += ct
            tot_api_tok += tt
            tot_tiktoken += count_toks(reply)

            code = extract_code(reply)
            exec_ok, diag, exec_ms = run_forma(dialect, code, out_glb)
            vr = verify_mesh(out_glb, REF_DIR / f"{task.id}.glb", expected_bbox=task.expected_bbox) if exec_ok else None
            fail_cat = classify_forma_failure(exec_ok, diag, vr)
            last_failure = fail_cat
            last_vr = vr

            turns_log.append({
                "turn": turn,
                "usage": usage,
                "code_tiktokens": count_toks(code),
                "exec_ok": exec_ok,
                "exec_ms": round(exec_ms, 2),
                "failure_category": fail_cat,
                "verify": asdict(vr) if vr else None,
                "code": code,
                "forma_obs": diag,
            })

            if vr and vr.passed:
                passed_turn = turn
                break

            messages.append({"role": "assistant", "content": reply})
            if not exec_ok:
                fb = f"Forma error (rolled back):\n{diag}\nFix and output ONLY the corrected ```{dialect}``` block."
            else:
                assert vr is not None
                # Give the model Forma's own compact ~100-tok observation + failed invariant check
                fb = (
                    f"Forma state:\n{diag}\n"
                    f"Failed target check: {', '.join(vr.fail_reasons)}. "
                    f"Fix and output ONLY the corrected ```{dialect}``` block."
                )
            tot_tiktoken += count_toks(fb)
            messages.append({"role": "user", "content": fb})

    return {
        "dialect": dialect,
        "model": model,
        "task_id": task.id,
        "category": task.category,
        "passed": passed_turn is not None,
        "pass_at_1": passed_turn == 1,
        "passed_turn": passed_turn,
        "turns_used": len(turns_log),
        "total_api_prompt_tokens": tot_prompt_tok,
        "total_api_completion_tokens": tot_comp_tok,
        "total_api_tokens": tot_api_tok,
        "total_o200k_tokens": tot_tiktoken,
        "final_failure_category": last_failure,
        "final_verify": asdict(last_vr) if last_vr else None,
        "turns": turns_log,
    }


def run_dialect(api_key: str, dialect: str) -> List[Dict[str, Any]]:
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"ablation_{dialect}.json"
    ckpt_file = out_dir / f"ablation_{dialect}.jsonl"

    sys_prompt = get_system_prompt(dialect)
    print(f"\n=== RUNNING ABLATION: dialect={dialect} (sys_prompt={count_toks(sys_prompt)} o200k tok) ===", flush=True)

    done: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if ckpt_file.exists():
        for ln in ckpt_file.read_text().splitlines():
            if ln.strip():
                rec = json.loads(ln)
                done[(rec["model"], rec["task_id"])] = rec

    jobs = [(m, t) for m in MODELS for t in TASKS if (m, t.id) not in done]
    results: List[Dict[str, Any]] = list(done.values())
    t0 = time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(run_one_trial, api_key, m, dialect, sys_prompt, t): (m, t.id) for m, t in jobs}
        for fut in concurrent.futures.as_completed(futs):
            m, tid = futs[fut]
            try:
                res = fut.result()
                with WRITE_LOCK:
                    results.append(res)
                    with ckpt_file.open("a") as f:
                        f.write(json.dumps(res) + "\n")
                st = f"PASS(t{res['passed_turn']})" if res["passed"] else f"FAIL({res['final_failure_category']})"
                iou = res["final_verify"]["volumetric_iou"] if res["final_verify"] else 0.0
                ms = res["turns"][-1]["exec_ms"]
                print(
                    f"[{dialect:7s} {len(results):2d}/{len(MODELS)*len(TASKS)}] {m:28s} {tid:18s} {st:32s} "
                    f"api={res['total_api_tokens']:4d} code={sum(x['code_tiktokens'] for x in res['turns']):3d} {ms:5.1f}ms IoU={iou:.3f}",
                    flush=True,
                )
            except Exception as e:
                print(f"[ERR {dialect}] {m} {tid}: {e}", flush=True)

    elapsed = time.perf_counter() - t0
    results.sort(key=lambda r: (r["model"], r["task_id"]))
    out_file.write_text(json.dumps({"dialect": dialect, "elapsed_sec": round(elapsed, 1), "trials": results}, indent=2))
    return results


def summarize(label: str, trials: List[Dict[str, Any]]) -> None:
    print(f"\n=== SUMMARY: {label} ===")
    print(f"{'Model':28s} {'Pass@1':>7s} {'Pass@3':>7s} {'MedAPI(P)':>10s} {'MeanAPI(P)':>11s} {'MedCode':>8s} {'MeanIoU':>8s} {'MedMS':>7s}")
    for m in MODELS:
        sub = [r for r in trials if r["model"] == m]
        p1 = sum(1 for r in sub if r["pass_at_1"])
        p3 = sum(1 for r in sub if r["passed"])
        psub = [r for r in sub if r["passed"]]
        api_p = sorted(r["total_api_tokens"] for r in psub)
        med_api = api_p[len(api_p) // 2] if api_p else 0
        mean_api = int(round(sum(api_p) / len(api_p))) if api_p else 0
        code_p = sorted(sum(t["code_tiktokens"] for t in r["turns"]) for r in psub)
        med_code = code_p[len(code_p) // 2] if code_p else 0
        ious = [r["final_verify"]["volumetric_iou"] for r in sub if r["final_verify"]]
        miou = sum(ious) / len(sub) if sub else 0.0
        execs = sorted(t["exec_ms"] for r in sub for t in r["turns"] if t["exec_ok"])
        med_ms = execs[len(execs) // 2] if execs else 0.0
        print(f"{m:28s} {p1:2d}/{len(sub):<4d} {p3:2d}/{len(sub):<4d} {med_api:10d} {mean_api:11d} {med_code:8d} {miou:8.3f} {med_ms:6.1f}ms")


def main() -> None:
    api_key = load_api_key()
    dialects = sys.argv[1:] if len(sys.argv) > 1 else ["pipe", "compact"]
    all_runs: Dict[str, List[Dict[str, Any]]] = {}
    for d in dialects:
        all_runs[d] = run_dialect(api_key, d)

    base_path = Path(__file__).resolve().parent / "results" / "baseline_bpy.json"
    if base_path.exists():
        summarize("Baseline: Stock Blender 5.3 (bpy)", json.loads(base_path.read_text())["trials"])
    for d, tr in all_runs.items():
        summarize(f"Forma Candidate: {d}", tr)


if __name__ == "__main__":
    main()
