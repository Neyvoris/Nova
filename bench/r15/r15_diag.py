"""Round 11-15 diagnostics from the bridge's request log (read-only, no model).

    python -I bench\\r15\\r15_diag.py [request_metrics.jsonl] [--last N] [--json]

Groups the logged requests and prints what Rounds 11-15 look at:
  * prefix reuse: how each request started (extend / checkpoint / snapshot /
    snapshot_point / none), cached vs new tokens, the worst re-reads;
  * prefill by new-token bucket (1-8, 9-64, 65-256, 257-1024, 1025-4096, 4097+):
    count, median ms, median tok/s, which path (incremental / grouped / mixed);
  * decode by context bucket: median tok/s and p95 step;
  * first token vs first visible word (hidden reasoning, tool calls);
  * expert sources (GPU / RAM / SSD %), VRAM refusals, SSD KiB per token.
Only numbers that are in the log are shown; nothing is estimated."""
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
BUCKETS = [(1, 8), (9, 64), (65, 256), (257, 1024), (1025, 4096), (4097, 10 ** 9)]
CTX = [(0, 4096), (4097, 16384), (16385, 32768), (32769, 65536), (65537, 10 ** 9)]


def med(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return round(statistics.median(values), 1) if values else None


def p95(values):
    values = sorted(v for v in values if isinstance(v, (int, float)))
    return round(values[min(len(values) - 1, int(len(values) * 0.95))], 1) if values else None


def label(lo, hi):
    return f"{lo}+" if hi >= 10 ** 9 else f"{lo}-{hi}"


def analyse(records):
    out = {"requests": len(records)}
    reuse = {}
    for r in records:
        reuse[r.get("reuse", "unknown")] = reuse.get(r.get("reuse", "unknown"), 0) + 1
    out["reuse"] = reuse
    worst = sorted((r for r in records if r.get("prefill_tokens")), key=lambda r: -r.get("prefill_ms", 0))[:5]
    out["worst_prefills"] = [{k: r.get(k) for k in ("finished_at", "prompt_tokens", "cached_tokens", "prefill_tokens",
                                                     "prefill_ms", "prefill_tps", "reuse", "snapshot_restore_ms",
                                                     "first_token_ms", "first_visible_token_ms", "source")}
                             for r in worst]
    rows = []
    for lo, hi in BUCKETS:
        sel = [r for r in records if lo <= (r.get("prefill_tokens") or 0) <= hi]
        if not sel:
            continue
        modes = {}
        for r in sel:
            modes[r.get("prefill_mode", "?")] = modes.get(r.get("prefill_mode", "?"), 0) + 1
        rows.append({"new_tokens": label(lo, hi), "n": len(sel), "median_ms": med([r.get("prefill_ms") for r in sel]),
                     "median_tok_s": med([r.get("prefill_tps") for r in sel]), "paths": modes})
    out["prefill_by_new_tokens"] = rows
    rows = []
    for lo, hi in CTX:
        sel = [r for r in records if lo <= (r.get("prompt_tokens") or 0) <= hi and r.get("decode_tps")]
        if sel:
            rows.append({"context": label(lo, hi), "n": len(sel), "median_decode_tps": med([r["decode_tps"] for r in sel]),
                         "min_decode_tps": round(min(r["decode_tps"] for r in sel), 1),
                         "p95_step_ms": med([r.get("step_p95_ms") for r in sel]),
                         "gpu_expert_pct": med([r.get("gpu_expert_pct") for r in sel]),
                         "ssd_expert_pct": med([r.get("ssd_expert_pct") for r in sel])})
    out["decode_by_context"] = rows
    gaps = [(r.get("first_visible_token_ms") or 0) - (r.get("first_token_ms") or 0) for r in records
            if r.get("first_visible_token_ms") and r.get("first_token_ms")]
    out["first_visible_minus_first_token_ms"] = {"n": len(gaps), "median": med(gaps), "p95": p95(gaps),
                                                 "max": max(gaps) if gaps else None}
    out["reasoning_end_ms"] = med([r.get("reasoning_end_after_first_ms") for r in records])
    out["vram_refusals_total"] = sum(int(r.get("vram_refusals") or 0) for r in records)
    out["ssd_kib_per_token"] = med([r.get("ssd_kib_per_token") for r in records])
    return out


def main(argv):
    path = ROOT / "chat" / "logs" / "request_metrics.jsonl"
    last, as_json = None, False
    args = list(argv)
    while args:
        a = args.pop(0)
        if a == "--last":
            last = int(args.pop(0))
        elif a == "--json":
            as_json = True
        else:
            path = pathlib.Path(a)
    records = []
    for line in path.read_text("utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("reason") in ("error", "preempted") or r.get("source") == "system prompt":
            continue
        records.append(r)
    if last:
        records = records[-last:]
    result = analyse(records)
    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
        return
    print(f"{path}  ·  {result['requests']} requests")
    print("reuse:", ", ".join(f"{k} {v}" for k, v in sorted(result["reuse"].items(), key=lambda kv: -kv[1])))
    print("\nprefill by new tokens:")
    for r in result["prefill_by_new_tokens"]:
        print(f"  {r['new_tokens']:>10}: n={r['n']:<4} median {r['median_ms']} ms, {r['median_tok_s']} tok/s, paths {r['paths']}")
    print("\ndecode by context:")
    for r in result["decode_by_context"]:
        print(f"  {r['context']:>12}: n={r['n']:<4} median {r['median_decode_tps']} tok/s (min {r['min_decode_tps']}), "
              f"p95 step {r['p95_step_ms']} ms, GPU experts {r['gpu_expert_pct']} %, SSD {r['ssd_expert_pct']} %")
    g = result["first_visible_minus_first_token_ms"]
    print(f"\nfirst visible word after first token: median {g['median']} ms, p95 {g['p95']}, max {g['max']} (n={g['n']})")
    print("\nworst prefills:")
    for r in result["worst_prefills"]:
        print("  ", r)
    print(f"\nVRAM refusals logged in records: {result['vram_refusals_total']} · SSD KiB/token median {result['ssd_kib_per_token']}")


if __name__ == "__main__":
    main(sys.argv[1:])
