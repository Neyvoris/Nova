"""Focused 4-Model v0.2 Re-Test (SUITE_6 x 4 representative models at low reasoning).

Compares v0.2 (BVH Möller-guarded batch kernel + chained bevel fix + forgiving kwargs)
against v0.1 recorded trials across:
  - anthropic/claude-opus-5.5 (low)
  - anthropic/claude-haiku-5.5 (low)
  - openai/gpt-6.2-sol (low)
  - google/gemini-4-hydrogen (low)

Resource-safe: max_workers=2 HTTP threads, zero Blender needed for Forma execution.
"""
from __future__ import annotations

import concurrent.futures
import json
import statistics
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from eval_ablation import FORMA_BIN, classify_forma_failure, extract_code, get_system_prompt, run_forma
from eval_baseline import count_toks, load_api_key
from eval_matrix import SUITE_6, call_openrouter_level
from tasks import REF_DIR, TASK_BY_ID
from verify import verify_mesh

OUT_FILE = Path(__file__).resolve().parent / "results" / "v2_retest.json"

MODELS_4 = [
    "anthropic/claude-opus-5.5",
    "anthropic/claude-haiku-5.5",
    "openai/gpt-6.2-sol",
    "google/gemini-4-hydrogen",
]


def run_one(api_key: str, model: str, task_id: str) -> Dict[str, Any]:
    task = TASK_BY_ID[task_id]
    sys_prompt = get_system_prompt("pipe")
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"Build the following 3D asset in Forma-Pipe:\n\n{task.prompt}"},
    ]
    total_prompt = 0
    total_comp = 0
    total_api_ms = 0.0
    total_exec_ms = 0.0
    t1_pass = False
    t2_pass = False
    last_iou = 0.0
    last_cd = 999.0
    last_err = ""
    last_code = ""

    with tempfile.TemporaryDirectory() as td:
        for turn in (1, 2):
            t0 = time.perf_counter()
            raw, usage = call_openrouter_level(api_key, model, messages, "low", temperature=0.0)
            total_api_ms += (time.perf_counter() - t0) * 1000.0
            total_prompt += int(usage.get("prompt_tokens") or count_toks(sys_prompt + task.prompt))
            total_comp += int(usage.get("completion_tokens") or count_toks(raw))
            code = extract_code(raw)
            last_code = code

            out_glb = Path(td) / f"{task_id}_t{turn}.glb"
            ok_exec, out_text, exec_ms = run_forma("pipe", code, out_glb)
            total_exec_ms += exec_ms

            if ok_exec and out_glb.exists():
                vr = verify_mesh(out_glb, REF_DIR / f"{task_id}.glb", expected_bbox=task.expected_bbox, check_blender=False)
                last_iou = vr.volumetric_iou
                last_cd = vr.chamfer
                if vr.passed:
                    if turn == 1:
                        t1_pass = True
                    t2_pass = True
                    last_err = ""
                    break
                last_err = f"geom_fail: {vr.fail_reasons} | obs: {out_text}"
            else:
                last_err = f"exec_err: {out_text}"

            if turn == 1:
                messages.append({"role": "assistant", "content": raw})
                messages.append({
                    "role": "user",
                    "content": (
                        f"Your previous Forma-Pipe script failed verification:\n{last_err}\n\n"
                        "Return ONLY a corrected ```forma code block matching the exact dimensions."
                    ),
                })

    return {
        "model": model,
        "task_id": task_id,
        "turn1_pass": t1_pass,
        "turn2_pass": t2_pass,
        "prompt_tokens": total_prompt,
        "completion_tokens": total_comp,
        "total_tokens": total_prompt + total_comp,
        "code_tokens": count_toks(last_code),
        "api_ms": round(total_api_ms, 1),
        "exec_ms": round(total_exec_ms, 2),
        "iou": round(last_iou, 4),
        "chamfer": round(last_cd, 5),
        "error": last_err[:220],
    }


def main() -> None:
    api_key = load_api_key()
    jobs = [(m, tid) for m in MODELS_4 for tid in SUITE_6]
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = {pool.submit(run_one, api_key, m, tid): (m, tid) for (m, tid) in jobs}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            tag = "P@1" if r["turn1_pass"] else ("P@2" if r["turn2_pass"] else "FAIL")
            print(
                f"  [{tag:4s}] {r['model']:30s} {r['task_id']:18s} "
                f"exec={r['exec_ms']:6.2f}ms tok={r['total_tokens']:4d} IoU={r['iou']:.3f} {r['error'][:60]}",
                flush=True,
            )

    results.sort(key=lambda r: (MODELS_4.index(r["model"]), SUITE_6.index(r["task_id"])))
    OUT_FILE.write_text(json.dumps(results, indent=2))

    print("\n=== v0.2 4-MODEL RE-TEST SUMMARY (SUITE_6, low reasoning) ===")
    for m in MODELS_4:
        sub = [r for r in results if r["model"] == m]
        p1 = sum(r["turn1_pass"] for r in sub)
        p2 = sum(r["turn2_pass"] for r in sub)
        med_exec = statistics.median(r["exec_ms"] for r in sub)
        avg_tok = statistics.mean(r["total_tokens"] for r in sub)
        avg_iou = statistics.mean(r["iou"] for r in sub)
        print(f"  {m:30s} Pass@1={p1}/{len(sub)} ({100*p1/len(sub):5.1f}%) Pass@2={p2}/{len(sub)} ({100*p2/len(sub):5.1f}%) med_exec={med_exec:5.2f}ms avg_tok={avg_tok:6.0f} avg_IoU={avg_iou:.3f}")

    p1_all = sum(r["turn1_pass"] for r in results)
    p2_all = sum(r["turn2_pass"] for r in results)
    med_exec_all = statistics.median(r["exec_ms"] for r in results)
    print(f"  {'OVERALL (24 trials)':30s} Pass@1={p1_all}/24 ({100*p1_all/24:5.1f}%) Pass@2={p2_all}/24 ({100*p2_all/24:5.1f}%) med_exec={med_exec_all:5.2f}ms")


if __name__ == "__main__":
    main()
