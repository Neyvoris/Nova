"""Autonomous Karpathy-style Autoresearch Hill-Climber for `forma-core`.

Continuously proposes targeted algorithmic optimizations to a chosen Rust kernel file
(e.g. `crates/forma-core/src/boolean.rs`, `mesh.rs`, `render.rs`, `invariants.rs`),
compiles in release mode, measures median latency via `perf_bench`, verifies strict
invariants via `kernel_tests` + 11,000-op `fuzz_invariants` + byte-identical `.glb`
determinism, and keeps ONLY verified speedups (>= 2% faster, 0 invariant regressions).

Usage:
  python3 bench/autoresearch_runner.py --target crates/forma-core/src/boolean.rs --iters 10 --model anthropic/claude-opus-5.5
  python3 bench/autoresearch_runner.py --dry-run   # Just measure baseline & verify all gates
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Optional, Tuple

from eval_baseline import load_api_key
from eval_matrix import call_openrouter_level

FORMA_ROOT = Path(__file__).resolve().parent.parent
LOG_FILE = FORMA_ROOT / "bench/results/autoresearch_log.jsonl"


def cargo_env() -> dict:
    env = os.environ.copy()
    env.setdefault("CARGO_BUILD_JOBS", "2")
    if Path("/Library/Developer/CommandLineTools").exists():
        env.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
    return env


def run_perf_bench() -> Tuple[bool, float, str]:
    p = subprocess.run(
        ["cargo", "run", "--release", "--offline", "-p", "forma-core", "--example", "perf_bench"],
        cwd=str(FORMA_ROOT),
        env=cargo_env(),
        text=True,
        capture_output=True,
        timeout=180,
    )
    if p.returncode != 0:
        return False, float("inf"), p.stderr[-1500:]
    m = re.search(r"TOTAL SUITE SCORE \(lower is better\):\s*([0-9.]+)\s*ms", p.stdout)
    if not m:
        return False, float("inf"), "Could not parse TOTAL SUITE SCORE"
    return True, float(m.group(1)), p.stdout


def verify_all_rust_gates() -> Tuple[bool, str]:
    p = subprocess.run(
        ["cargo", "test", "--release", "--offline", "-p", "forma-core", "--", "--test-threads=1"],
        cwd=str(FORMA_ROOT),
        env=cargo_env(),
        text=True,
        capture_output=True,
        timeout=180,
    )
    return p.returncode == 0, (p.stdout + "\n" + p.stderr)[-1500:]


def apply_search_replace_blocks(src: str, reply: str) -> Tuple[Optional[str], int]:
    """Apply one or more <<<SEARCH ... === ... >>>REPLACE blocks cleanly."""
    blocks = re.findall(r"<<<SEARCH\s*\n(.*?)\n===\s*\n(.*?)\n>>>REPLACE", reply, re.DOTALL)
    if not blocks:
        return None, 0
    out = src
    applied = 0
    for target, repl in blocks:
        if target in out:
            out = out.replace(target, repl, 1)
            applied += 1
    return (out if applied > 0 else None), applied


def propose_patch(
    api_key: str,
    model: str,
    rel_target: str,
    current_src: str,
    bench_out: str,
    history_summary: str,
) -> Tuple[str, Optional[str]]:
    prompt = (
        f"You are an elite Rust systems & computational-geometry kernel optimizer.\n"
        f"Target file: `{rel_target}` (pure Rust, zero new crates, 100% deterministic!).\n\n"
        f"Latest `perf_bench` output:\n```\n{bench_out}\n```\n\n"
        f"Recent hill-climb history:\n{history_summary}\n\n"
        f"Propose ONE focused, high-leverage optimization to `{rel_target}` that reduces `TOTAL SUITE SCORE` "
        f"while preserving 100% watertightness (`WT=ok, NM=0`), exact volumes, and deterministic `.glb` output.\n"
        f"Line 1: your concise 1-sentence hypothesis.\n"
        f"Then emit 1 to 3 exact surgical patch blocks in this exact format (no full-file dump):\n"
        f"<<<SEARCH\n<exact existing lines from file>\n===\n<replacement Rust lines>\n>>>REPLACE\n\n"
        f"Current `{rel_target}`:\n```rust\n{current_src}\n```"
    )
    reply, _ = call_openrouter_level(
        api_key,
        model,
        [{"role": "user", "content": prompt}],
        level="low",
        temperature=0.2,
    )
    hyp = reply.splitlines()[0][:180] if reply.strip() else "optimization"
    patched, n_applied = apply_search_replace_blocks(current_src, reply)
    if n_applied == 0:
        return hyp, None
    return hyp, patched


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="crates/forma-core/src/boolean.rs")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--model", default="anthropic/claude-opus-5.5")
    ap.add_argument("--min-gain-pct", type=float, default=2.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ok, best_ms, bench_out = run_perf_bench()
    if not ok:
        raise SystemExit(f"Baseline perf_bench failed:\n{bench_out}")
    print(f"[BASELINE] TOTAL SUITE SCORE = {best_ms:.2f} ms")
    if args.dry_run:
        g_ok, g_out = verify_all_rust_gates()
        print(f"[DRY-RUN GATES] {'PASS' if g_ok else 'FAIL'}")
        if not g_ok:
            print(g_out)
        return

    api_key = load_api_key()
    target_path = FORMA_ROOT / args.target
    backup_path = target_path.with_suffix(target_path.suffix + ".ar_bak")
    history = []

    for it in range(1, args.iters + 1):
        src = target_path.read_text()
        hist_txt = "\n".join(history[-6:]) or "(none yet)"
        t0 = time.perf_counter()
        hyp, cand_src = propose_patch(api_key, args.model, args.target, src, bench_out, hist_txt)
        if not cand_src or len(cand_src) < 100:
            print(f"[Iter {it}] SKIP — no valid Rust code block returned")
            continue

        shutil.copy2(target_path, backup_path)
        target_path.write_text(cand_src)
        ok_b, cand_ms, cand_out = run_perf_bench()
        kept = False
        reason = ""
        if not ok_b:
            reason = f"build/bench failed: {cand_out[:120]}"
        elif cand_ms > best_ms * (1.0 - args.min_gain_pct / 100.0):
            reason = f"no speedup ({cand_ms:.2f} ms vs best {best_ms:.2f} ms)"
        else:
            ok_g, g_out = verify_all_rust_gates()
            if ok_g:
                kept = True
                gain = best_ms / cand_ms
                reason = f"KEPT {best_ms:.2f} -> {cand_ms:.2f} ms ({gain:.2f}x)"
                best_ms = cand_ms
                bench_out = cand_out
            else:
                reason = f"gate failed: {g_out[:120]}"

        if kept:
            backup_path.unlink(missing_ok=True)
        else:
            shutil.move(str(backup_path), str(target_path))

        rec = {
            "iter": it,
            "target": args.target,
            "model": args.model,
            "hypothesis": hyp,
            "cand_ms": cand_ms if ok_b else None,
            "best_ms": best_ms,
            "kept": kept,
            "reason": reason,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        with LOG_FILE.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        history.append(f"Iter {it} ({'KEEP' if kept else 'REVERT'}): {hyp} -> {reason}")
        print(f"[Iter {it}] {'KEEP' if kept else 'REVERT'} | {reason} | {hyp}")


if __name__ == "__main__":
    main()
