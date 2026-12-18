"""Phase 1.2 Baseline Evaluation: Stock headless Blender 5.3 (bpy) across 4 LLM families.

Runs each model on the 12 modeling tasks (up to 3 turns per task), executes the generated
Python script in stock Blender 5.3 (--background --factory-startup), verifies output with
the independent trimesh/scipy verifier, and records raw transcripts, API token usage,
tiktoken counts, geometric fidelity, and a failure-mode taxonomy.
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
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import tiktoken

from tasks import BLENDER_BIN, REF_DIR, TASKS, TaskSpec
from verify import VerifyResult, verify_mesh

# Serialize local Blender invocations so peak RAM stays <= 250 MB and CPU/GPU never spikes.
BLENDER_LOCK = threading.Lock()
WRITE_LOCK = threading.Lock()

MODELS = [
    "anthropic/claude-opus-5.5",
    "google/gemini-4-neon",
    "openai/gpt-6.2-astra",
    "tencent/hy4-flash",
]

SYSTEM_PROMPT_BPY = """You are a 3D modeling agent writing headless Python scripts for Blender 5.3 (`bpy` / `bmesh`).
Requirements:
- Start from an empty scene (`bpy.ops.wm.read_factory_settings(use_empty=True)`).
- Use right-handed Z-up coordinates in meters.
- Export the final mesh to the filepath stored in global variable `OUT_PATH` using:
  `bpy.ops.export_scene.gltf(filepath=OUT_PATH, export_format='GLB', export_yup=False)`
- Output ONLY a single ```python ... ``` code block (no prose outside the block)."""

ENC = tiktoken.get_encoding("o200k_base")


def count_toks(text: str) -> int:
    return len(ENC.encode(text or ""))


def load_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    local_env = Path(__file__).resolve().parent.parent / ".env"
    if local_env.exists():
        for line in local_env.read_text().splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError("OPENROUTER_API_KEY not found in environment or .env file")


def call_openrouter(
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 3200,
    temperature: float = 0.0,
) -> Tuple[str, Dict[str, Any]]:
    reasoning_cfg = {"enabled": False} if "hy4" in model else {"effort": "low"}
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning": reasoning_cfg,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/wrong-nebula/forma",
            "X-Title": "forma-3d-bench",
        },
        method="POST",
    )
    last_err = None
    for attempt in range(2):
        try:
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            dt = (time.perf_counter() - t0) * 1000
            if "error" in raw:
                raise RuntimeError(f"OpenRouter error: {raw['error']}")
            choice = raw["choices"][0]["message"]
            content = choice.get("content") or ""
            usage = raw.get("usage") or {}
            usage["api_latency_ms"] = round(dt, 1)
            return content, usage
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"OpenRouter failed for {model}: {last_err}")


def extract_python(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def run_bpy_script(code: str, out_path: Path) -> Tuple[bool, str, float]:
    full = f"OUT_PATH = {str(out_path)!r}\n" + code + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(full)
        sp = f.name
    t0 = time.perf_counter()
    try:
        with BLENDER_LOCK:
            r = subprocess.run(
                [BLENDER_BIN, "--background", "--factory-startup", "--python-exit-code", "1", "--python", sp],
                capture_output=True,
                text=True,
                timeout=30,
            )
        dt = (time.perf_counter() - t0) * 1000
        ok = r.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0
        diag = (r.stderr or "") + "\n" + (r.stdout or "")
        # Trim Blender startup banner noise
        lines = [ln for ln in diag.splitlines() if ln.strip() and not ln.startswith("Blender ")]
        return ok, "\n".join(lines[-25:]), dt
    except subprocess.TimeoutExpired:
        return False, "ERROR: Blender execution timed out after 30s", 30000.0
    finally:
        if os.path.exists(sp):
            os.unlink(sp)


def classify_failure(exec_ok: bool, diag: str, vr: Optional[VerifyResult]) -> str:
    if not exec_ok:
        d = diag.lower()
        if "attributeerror" in d or "typeerror" in d or "keyerror" in d or "unexpected keyword" in d:
            return "blender_api_or_version_error"
        if "syntaxerror" in d or "indentationerror" in d:
            return "python_syntax_error"
        if "runtimeerror" in d and ("context" in d or "poll" in d or "mode" in d):
            return "bpy_context_or_mode_error"
        if "timed out" in d:
            return "timeout"
        return "runtime_or_missing_export"
    assert vr is not None
    if vr.passed:
        return "passed"
    if not vr.valid_load:
        return "invalid_glb_load"
    if not vr.watertight or vr.non_manifold_edges > 0:
        return "boolean_or_topology_non_manifold"
    if vr.bbox_err > 0.15:
        return "coordinate_or_axis_error"
    return "geometry_mismatch_low_iou"


def run_one_trial(api_key: str, model: str, task: TaskSpec, max_turns: int = 3) -> Dict[str, Any]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_BPY},
        {"role": "user", "content": task.prompt},
    ]
    turns_log: List[Dict[str, Any]] = []
    tot_prompt_tok = 0
    tot_comp_tok = 0
    tot_api_tok = 0
    tot_tiktoken = count_toks(SYSTEM_PROMPT_BPY) + count_toks(task.prompt)
    passed_turn: Optional[int] = None
    last_vr: Optional[VerifyResult] = None
    last_failure = "unknown"

    with tempfile.TemporaryDirectory() as td:
        for turn in range(1, max_turns + 1):
            out_glb = Path(td) / f"{task.id}_t{turn}.glb"
            reply, usage = call_openrouter(api_key, model, messages)
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            tt = int(usage.get("total_tokens") or (pt + ct))
            tot_prompt_tok += pt
            tot_comp_tok += ct
            tot_api_tok += tt
            tot_tiktoken += count_toks(reply)

            code = extract_python(reply)
            exec_ok, diag, exec_ms = run_bpy_script(code, out_glb)
            vr = verify_mesh(out_glb, REF_DIR / f"{task.id}.glb", expected_bbox=task.expected_bbox) if exec_ok else None
            fail_cat = classify_failure(exec_ok, diag, vr)
            last_failure = fail_cat
            last_vr = vr

            turns_log.append({
                "turn": turn,
                "usage": usage,
                "code_tiktokens": count_toks(code),
                "exec_ok": exec_ok,
                "exec_ms": round(exec_ms, 1),
                "failure_category": fail_cat,
                "verify": asdict(vr) if vr else None,
                "code": code,
                "diag_tail": diag[-600:],
            })

            if vr and vr.passed:
                passed_turn = turn
                break

            # Standard headless bpy error feedback for repair turn
            messages.append({"role": "assistant", "content": reply})
            if not exec_ok:
                fb = f"Blender exited with an error or produced no GLB:\n{diag[-1000:]}\nFix the script and output ONLY the corrected ```python``` block."
            else:
                assert vr is not None
                fb = (
                    f"Script ran, but exported mesh failed checks ({', '.join(vr.fail_reasons)}): "
                    f"watertight={vr.watertight}, non_manifold_edges={vr.non_manifold_edges}, "
                    f"bbox=({[round(x,3) for x in vr.bbox_min]}..{[round(x,3) for x in vr.bbox_max]}), "
                    f"vol={vr.volume:.3f}. Fix the geometry and output ONLY the corrected ```python``` block."
                )
            tot_tiktoken += count_toks(fb)
            messages.append({"role": "user", "content": fb})

    return {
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


def main() -> None:
    api_key = load_api_key()
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "baseline_bpy.json"
    ckpt_file = out_dir / "baseline_bpy.jsonl"

    done: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if ckpt_file.exists():
        for ln in ckpt_file.read_text().splitlines():
            if ln.strip():
                rec = json.loads(ln)
                done[(rec["model"], rec["task_id"])] = rec

    jobs = [(m, t) for m in MODELS for t in TASKS if (m, t.id) not in done]
    results: List[Dict[str, Any]] = list(done.values())
    t_start = time.perf_counter()
    print(f"Starting baseline bpy eval: {len(done)} cached, {len(jobs)} remaining (max_workers=3, serialized Blender)", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(run_one_trial, api_key, m, t): (m, t.id) for m, t in jobs}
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
                print(
                    f"[{len(results):2d}/{len(MODELS)*len(TASKS)}] {m:28s} {tid:18s} {st:34s} "
                    f"api_tok={res['total_api_tokens']:5d} o200k={res['total_o200k_tokens']:4d} IoU={iou:.3f}",
                    flush=True,
                )
            except Exception as e:
                print(f"[ERR] {m} {tid}: {e}", flush=True)

    elapsed = time.perf_counter() - t_start
    results.sort(key=lambda r: (r["model"], r["task_id"]))
    out_file.write_text(json.dumps({"elapsed_sec": round(elapsed, 1), "trials": results}, indent=2))
    print(f"\nSaved {len(results)} trials to {out_file} in {elapsed:.1f}s")

    # Summary by model
    print("\n=== BASELINE BPY SUMMARY BY MODEL ===")
    print(f"{'Model':28s} {'Pass@1':>8s} {'Pass@3':>8s} {'MedTok(Pass)':>13s} {'MedTok(All)':>12s} {'MeanIoU':>8s}")
    for m in MODELS:
        sub = [r for r in results if r["model"] == m]
        p1 = sum(1 for r in sub if r["pass_at_1"])
        p3 = sum(1 for r in sub if r["passed"])
        toks_all = sorted(r["total_api_tokens"] for r in sub)
        toks_pass = sorted(r["total_api_tokens"] for r in sub if r["passed"])
        med_all = toks_all[len(toks_all) // 2] if toks_all else 0
        med_pass = toks_pass[len(toks_pass) // 2] if toks_pass else 0
        ious = [r["final_verify"]["volumetric_iou"] for r in sub if r["final_verify"]]
        miou = sum(ious) / len(sub) if sub else 0.0
        print(f"{m:28s} {p1:2d}/{len(sub):<5d} {p3:2d}/{len(sub):<5d} {med_pass:13d} {med_all:12d} {miou:8.3f}")

    # Failure taxonomy across all turns
    counts: Dict[str, int] = {}
    for r in results:
        for tr in r["turns"]:
            c = tr["failure_category"]
            counts[c] = counts.get(c, 0) + 1
    print("\n=== TURN-LEVEL FAILURE TAXONOMY (ALL MODELS) ===")
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {k:34s}: {v}")


if __name__ == "__main__":
    main()
