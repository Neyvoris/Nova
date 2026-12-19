# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = []
# ///
"""Round V15: auto performance controller for the Nova video engine (like the text engine's Round 10.3
adaptive controller, but for Wan 2.2 I2V A14B).

Inputs: resolution, frames (-> transformer tokens), steps, free VRAM / budget, available RAM, GPU
compute capability, attention kernels that work here, the user's quality preference
(exact | balanced | fast) and the MEASURED history in outputs\\wan\\perf-history.jsonl.

Outputs (knobs): attention backend, weight streaming mode, streaming slots / prefetch distance,
resident blocks, sequence chunk size, VAE tile mode, FP8 matmul; plus a time estimate with an error
band and the evidence used.

Rules
  * Performance knobs are chosen from history ONLY when a run with the same token count and steps
    exists ("same size"). Results of small tests are never scaled to 720p; without same-size evidence
    the controller falls back to the knob the preference allows and says "unverified at this size".
  * exact never enables an approximate knob (FP8 matmul, Sage INT8, reduced-precision VAE, changed
    VAE tile geometry). balanced adds exact-math speed knobs (custom streamer, cuDNN SDPA, residency,
    larger exact chunks). fast may add FP8 matmul (and Sage only with same-size evidence).
  * Every finished run appends one record (wan_video.py calls record()); bench folders can be
    imported with `ingest`. Recommendations therefore update automatically after future tests.

CLI (CPU only, never loads a model):
  python tools\\wan_autotune.py recommend --width 1280 --height 720 --frames 81 [--pref balanced]
  python tools\\wan_autotune.py ingest outputs\\wan\\bench\\20261219-225158 [...]
  python tools\\wan_autotune.py show [--last 20]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

NOVA = Path(__file__).resolve().parents[1]
HISTORY = NOVA / "outputs" / "wan" / "perf-history.jsonl"
PREFS = ("exact", "balanced", "fast")


def latent_tokens(width: int, height: int, frames: int) -> int:
    return ((frames - 1) // 4 + 1) * (height // 16) * (width // 16)


# ------------------------------------------------------------------ history
def load(path: Path | None = None) -> list[dict]:
    path = Path(path or HISTORY)
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def append(rec: dict, path: Path | None = None) -> None:
    path = Path(path or HISTORY)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def config_key(rec: dict) -> str:
    """Label of the knobs that matter for speed (used to group history)."""
    parts = [rec.get("weight_stream") or "diffusers", f"att={rec.get('attention') or 'auto'}",
             "fp8" if rec.get("fp8") else "bf16"]
    if rec.get("resident"):
        parts.append(f"res={rec['resident']}")
    if (rec.get("slots") or 2) != 2:
        parts.append(f"slots={rec['slots']}")
    if rec.get("vae_tiling") not in (None, "default"):
        parts.append(f"vae={rec['vae_tiling']}")
    if rec.get("vae_dtype") not in (None, "fp32"):
        parts.append(f"vae_{rec['vae_dtype']}")
    return ",".join(parts)


def from_meta(meta: dict, source: str = "run") -> dict:
    """History record from a wan_video.py result meta (the <video>.json)."""
    w, h, f = meta.get("width"), meta.get("height"), meta.get("frames")
    stages = meta.get("stage_seconds") or {}
    att = meta.get("attention")
    if isinstance(att, dict):
        att = att.get("resolved")
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": source, "ok": meta.get("ok", True),
           "gpu": meta.get("gpu"), "cc": meta.get("gpu_cc"), "width": w, "height": h, "frames": f,
           "tokens": latent_tokens(w, h, f) if w and h and f else None, "steps": meta.get("steps"),
           "lightx2v": meta.get("lightx2v"), "profile": meta.get("speed_profile", "quality"),
           "attention": att, "weight_stream": (meta.get("resolved") or {}).get("weight_stream",
                                                                                meta.get("weight_stream")),
           "slots": meta.get("stream_slots"), "resident": (meta.get("resolved") or {}).get("resident_blocks",
                                                                                         meta.get("resident_blocks")),
           "chunk": (meta.get("vram_plan") or {}).get("chunk"), "fp8": (meta.get("resolved") or {}).get(
               "fp8_matmul", meta.get("fp8_matmul")), "vae_tiling": meta.get("vae_tiling", "default"),
           "vae_dtype": meta.get("vae_dtype", "fp32"), "total_s": meta.get("total_seconds"),
           "step_s": meta.get("step_seconds"), "vae_encode_s": stages.get("vae_encode"),
           "vae_decode_s": stages.get("vae_decode"), "denoise_s": stages.get("denoise_total"),
           "peak_alloc_gb": meta.get("peak_vram_alloc_gb"), "peak_reserved_gb": meta.get("peak_vram_reserved_gb"),
           "peak_rss_gb": meta.get("peak_rss_gb"), "bubble_ms": meta.get("bubble_ms_mean"),
           "block_ms": meta.get("block_ms_mean"), "fallbacks": meta.get("fallbacks")}
    rec["key"] = config_key(rec)
    return rec


def ingest_bench(folder: Path) -> list[dict]:
    """Turn a wan_bench.py folder into history records (MEASURED numbers only)."""
    folder = Path(folder)
    res = folder / "results.jsonl"
    if not res.is_file():
        return []
    settings = {}
    try:
        settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    out = []
    for line in res.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        meta_p = Path(r.get("out", "")).with_suffix(".json")
        meta = {}
        if meta_p.is_file():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
            except ValueError:
                meta = {}
        meta.setdefault("width", r.get("width"))
        meta.setdefault("height", r.get("height"))
        meta.setdefault("frames", r.get("frames"))
        meta.setdefault("total_seconds", r.get("total_seconds"))
        meta.setdefault("step_seconds", r.get("step_seconds"))
        meta.setdefault("peak_vram_alloc_gb", r.get("peak_vram_alloc_gb"))
        meta["stage_seconds"] = r.get("stages") or {}
        meta["ok"] = bool(r.get("stable"))
        meta["peak_rss_gb"] = (r.get("peaks") or {}).get("rss_gb")
        blocks = r.get("blocks") or {}
        if blocks.get("bubble_ms"):
            meta["bubble_ms_mean"] = blocks["bubble_ms"].get("mean")
        if blocks.get("gpu_ms"):
            meta["block_ms_mean"] = blocks["gpu_ms"].get("mean")
        rec = from_meta(meta, source=f"bench:{folder.name}")
        rec["engine"] = r.get("engine")
        rec["extra"] = settings.get("extra") or []
        rec["bench_folder"] = str(folder)
        out.append(rec)
    return out


# ------------------------------------------------------------------ recommendation
def same_size(history: list[dict], tokens: int, steps: int = 4) -> list[dict]:
    return [h for h in history if h.get("ok") and h.get("tokens") == tokens and (h.get("steps") or 4) == steps
            and h.get("total_s")]


def _best(rows: list[dict], pred) -> dict | None:
    rows = [r for r in rows if pred(r)]
    return min(rows, key=lambda r: r["total_s"]) if rows else None


def estimate_time(width: int, height: int, frames: int, steps: int = 4, history: list[dict] | None = None,
                  key: str | None = None) -> dict:
    """Seconds with an error band. Same-size measured history first; else an analytic estimate (wide band)."""
    tokens = latent_tokens(width, height, frames)
    rows = same_size(history or [], tokens, steps)
    if key:
        exact_rows = [r for r in rows if r.get("key") == key]
        if exact_rows:
            rows = exact_rows
    if rows:
        vals = sorted(r["total_s"] for r in rows)
        mid = statistics.median(vals)
        spread = (vals[-1] - vals[0]) / 2 if len(vals) > 1 else 0.0
        err = max(spread, 0.08 * mid)
        return {"seconds": round(mid, 1), "err_s": round(err, 1), "basis": f"measured, {len(vals)} run(s) at "
                f"{tokens} tokens" + (" with this config" if key and rows[0].get("key") == key else ""),
                "measured": True}
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import wan_bench

        est = wan_bench.estimate(width, height, frames, steps)
        seconds = est["est_denoise_min"] * 60 * 1.35        # + load, VAE, swap (rough)
    except Exception:
        seconds = None
    return {"seconds": seconds and round(seconds, 1), "err_s": seconds and round(0.5 * seconds, 1),
            "basis": "ANALYTIC estimate, no measured run at this size (+/-50 %)", "measured": False}


def recommend(width: int, height: int, frames: int, steps: int = 4, pref: str = "exact",
              budget_gb: float | None = None, free_vram_gb: float | None = None, ram_avail_gb: float | None = None,
              cc: tuple | None = None, caps: dict | None = None, history: list[dict] | None = None,
              cuda: bool = True) -> dict:
    """Pure function (CPU-testable): knobs + evidence + time estimate."""
    if pref not in PREFS:
        raise ValueError(f"--quality-pref must be one of {PREFS}")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import wan_residency
    import wan_vae
    import wan_vram

    caps = caps or {}
    history = history or []
    tokens = latent_tokens(width, height, frames)
    rows = same_size(history, tokens, steps)
    ev, notes = [], []
    k = {"speed_profile": "auto", "quality_pref": pref, "tokens": tokens}

    # weight streaming
    if not cuda:
        k["weight_stream"] = "diffusers"
    else:
        cust = _best(rows, lambda r: r.get("weight_stream") == "custom")
        diff = _best(rows, lambda r: r.get("weight_stream") in (None, "diffusers"))
        if cust and diff:
            k["weight_stream"] = "custom" if cust["total_s"] <= diff["total_s"] else "diffusers"
            ev.append(f"same size: custom {cust['total_s']} s vs diffusers {diff['total_s']} s")
        else:
            k["weight_stream"] = "custom" if pref != "exact" else "diffusers"
            notes.append("weight streaming unverified at this size")

    # attention
    can_cudnn = caps.get("cudnn", True)
    att_rows = {}
    bf16_rows = [r for r in rows if not r.get("fp8")]
    for r in (bf16_rows or rows):                 # compare attention kernels with the matmul precision fixed
        a = str(r.get("attention") or "")
        name = "sage" if a.startswith("sage") else a
        if name and (name not in att_rows or r["total_s"] < att_rows[name]["total_s"]):
            att_rows[name] = r
    if pref == "exact":
        k["attention"] = "auto"
    elif pref == "fast" and "sage" in att_rows and "cudnn" in att_rows and \
            att_rows["sage"]["total_s"] < att_rows["cudnn"]["total_s"] and caps.get("sage_int8", True):
        k["attention"] = "sage"
        ev.append(f"same size: sage {att_rows['sage']['total_s']} s < cudnn {att_rows['cudnn']['total_s']} s")
    elif can_cudnn:
        k["attention"] = "cudnn"
        if "cudnn" in att_rows and "efficient" in att_rows:
            if att_rows["cudnn"]["total_s"] > att_rows["efficient"]["total_s"]:
                k["attention"] = "auto"
            ev.append(f"same size: cudnn {att_rows['cudnn']['total_s']} s vs efficient "
                      f"{att_rows['efficient']['total_s']} s")
        else:
            notes.append("cuDNN attention unverified at this size (falls back automatically)")
    else:
        k["attention"] = "auto"

    # matmul precision
    k["fp8_matmul"] = bool(pref == "fast" and cuda and (cc is None or tuple(cc) >= (8, 9)))
    k["allow_approximate"] = pref == "fast"

    # chunk
    k["chunk"] = "auto" if pref == "exact" else "auto-max"

    # residency / slots / prefetch
    measured_peak = None
    if rows:
        peaks = [r.get("peak_reserved_gb") or r.get("peak_alloc_gb") for r in rows]
        peaks = [p for p in peaks if p]
        measured_peak = max(peaks) if peaks else None
    budget = budget_gb if budget_gb is not None else (min(7.0, free_vram_gb - 0.5) if free_vram_gb else 6.0)
    p = wan_vram.plan(width, height, frames, budget, chunk="auto")
    act = max(p.est_peak_gb - p.weights_gb, 0.25)
    if measured_peak is not None:
        act = max(act, measured_peak - p.weights_gb)
        ev.append(f"measured peak {measured_peak} GiB at this size used for residency")
    bubble = _best(rows, lambda r: r.get("bubble_ms") and r.get("block_ms"))
    triple = bool(bubble and bubble["bubble_ms"] > 0.02 * bubble["block_ms"])
    if k["weight_stream"] == "custom" and pref != "exact":
        rp = wan_residency.plan_residency(budget, 0.356, 40, act, triple_buffer=triple)
        k["resident_blocks"] = rp.resident
        k["stream_slots"] = rp.slots
        k["residency"] = "adaptive"
        k["prefetch"] = rp.prefetch
        k["residency_plan"] = rp.as_dict()
        if measured_peak is None:
            notes.append("resident blocks from the ANALYTIC activation model (no measured peak at this size); "
                         "the adaptive rebalancer corrects it after the first step")
    else:
        k.update(resident_blocks=0, stream_slots=2, residency="off", prefetch=1)

    # VAE
    if pref == "fast":
        vp = wan_vae.tile_plan(width, height, "auto", max(budget - 0.5, 1.0))
        k["vae_tiling"] = "auto"
        k["vae_plan"] = vp.as_dict()
    else:
        k["vae_tiling"] = "default"
    k["vae_dtype"] = "fp32"

    # RAM guard
    if ram_avail_gb is not None and ram_avail_gb < 18:
        notes.append(f"only {ram_avail_gb:.1f} GB RAM available: one expert needs ~15 GB in RAM; "
                     "eager expert release is on")
    k["expert_release"] = "eager" if pref != "exact" else "gc"
    k["verified_same_size"] = bool(rows)
    k["evidence"] = ev
    k["notes"] = notes
    k["eta"] = estimate_time(width, height, frames, steps, history, key=None)
    return k


def apply_to_args(args, rec: dict, explicit: set[str], log=print) -> dict:
    """Write the recommendation into wan_video args (explicit flags win). Returns what changed."""
    changed = {}
    for key in ("weight_stream", "attention", "fp8_matmul", "allow_approximate", "chunk", "resident_blocks",
                "stream_slots", "residency", "vae_tiling", "vae_dtype", "expert_release"):
        if key in rec and key not in explicit and hasattr(args, key):
            if getattr(args, key) != rec[key]:
                changed[key] = rec[key]
            setattr(args, key, rec[key])
    log(f"Auto controller ({rec['quality_pref']}): {changed or 'no change'}; evidence {rec['evidence'] or 'none'}; "
        f"{'; '.join(rec['notes']) if rec['notes'] else 'verified at this size'}")
    return changed


# ------------------------------------------------------------------ CLI
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("recommend")
    r.add_argument("--width", type=int, default=832)
    r.add_argument("--height", type=int, default=480)
    r.add_argument("--frames", type=int, default=81)
    r.add_argument("--steps", type=int, default=4)
    r.add_argument("--pref", choices=PREFS, default="exact")
    r.add_argument("--budget-gb", type=float, default=6.4)
    r.add_argument("--ram-avail-gb", type=float, default=None)
    i = sub.add_parser("ingest")
    i.add_argument("folders", nargs="+")
    s = sub.add_parser("show")
    s.add_argument("--last", type=int, default=20)
    a = p.parse_args(argv)
    if a.cmd == "recommend":
        rec = recommend(a.width, a.height, a.frames, a.steps, a.pref, budget_gb=a.budget_gb,
                        ram_avail_gb=a.ram_avail_gb, history=load())
        print(json.dumps(rec, indent=1, ensure_ascii=False))
    elif a.cmd == "ingest":
        have = {(h.get("bench_folder"), h.get("engine"), h.get("total_s")) for h in load()}
        n = 0
        for folder in a.folders:
            for rec in ingest_bench(Path(folder)):
                if (rec.get("bench_folder"), rec.get("engine"), rec.get("total_s")) in have:
                    continue
                append(rec)
                n += 1
        print(f"{n} record(s) added to {HISTORY}")
    else:
        for h in load()[-a.last:]:
            print(f"{h.get('t')} {h.get('width')}x{h.get('height')}x{h.get('frames')} {h.get('key')} "
                  f"total {h.get('total_s')} s ok {h.get('ok')} ({h.get('source')})")


if __name__ == "__main__":
    main()
