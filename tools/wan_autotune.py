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
    if rec.get("temporal", "dense") != "dense" or rec.get("interpolate", 1) != 1:
        parts.append(f"{rec.get('temporal')}-x{rec.get('interpolate')}")
    return ",".join(parts)


def from_meta(meta: dict, source: str = "run") -> dict:
    """History record from a wan_video.py result meta (the <video>.json)."""
    w, h, f = meta.get("width"), meta.get("height"), meta.get("native_frames", meta.get("frames"))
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
           "block_ms": meta.get("block_ms_mean"), "fallbacks": meta.get("fallbacks"),
           # V16/V17: per-stage seconds (ETA priors), the denoise-only peak (residency) and the memory state
           "stage_s": {k: v for k, v in stages.items() if isinstance(v, (int, float))} or None,
           "lifecycle_s": meta.get("lifecycle_seconds"),
           "peak_denoise_alloc_gb": meta.get("peak_denoise_alloc_gb"),
           "peak_denoise_reserved_gb": meta.get("peak_denoise_reserved_gb"),
           "ram_avail_start_gb": meta.get("ram_avail_start_gb"), "memory_worst": meta.get("memory_worst"),
           "time_to_first_step": meta.get("time_to_first_step"),
           # V19.1: VAE tile timings, shared-memory peak, cache and cap state for rejection + tile selection
           "vae": vae_timings(meta.get("vae_runs")), "peak_shared_gb": meta.get("peak_shared_gb"),
           "shared_baseline_gb": meta.get("shared_baseline_gb"), "shared_initial_gb": meta.get("shared_initial_gb"),
           "temporal": meta.get("temporal", "dense"), "interpolate": meta.get("interpolate", 1),
           "physical_cap_gb": meta.get("physical_cap_gb"), "cond_cache": meta.get("cond_cache"),
           "error": meta.get("error")}
    rec["key"] = config_key(rec)
    return rec


# ------------------------------------------------------------------ V19.1: rejected configurations
SPILL_REJECT_GB = 1.0          # MEASURED: 1.83 GiB shared in 20261220-020631 came with a 54 % slower run
REGRESSION = 1.25              # slower than 1.25 x the best run of the same size AND the same knobs = regression


def vae_timings(vae_runs) -> list[dict] | None:
    """[{kind, tile 'HxW', tiles, s, ok}] from wan_video meta['vae_runs'] (MEASURED seconds per attempt)."""
    out = []
    for run in vae_runs or []:
        for att in run.get("attempts") or []:
            pl = att.get("plan") or {}
            out.append({"kind": run.get("kind"), "tile": f"{pl.get('tile_h')}x{pl.get('tile_w')}",
                        "tiling": pl.get("tiling"), "tiles": pl.get("tiles"),
                        "geometry": [pl.get(n) for n in ("tile_h","tile_w","stride_h","stride_w")], "s": att.get("s"),
                        "ok": bool(att.get("ok")) and not run.get("fp32_retry"), "dtype": run.get("dtype"), "budget_gb": run.get("budget_gb")})
    return out or None


def rejection(rec: dict, history: list[dict] | None = None) -> str | None:
    """Why a history record must never be selected again (None = acceptable). Pure."""
    err = str(rec.get("error") or "")
    if "OutOfMemory" in err or "CUDA out of memory" in err or "OOM" in err:
        return "CUDA OOM"
    if not rec.get("ok", True):
        return None if "Cancel" in err else "failed"
    sh = rec.get("peak_shared_gb")
    base = rec.get("shared_baseline_gb")
    initial = rec.get("shared_initial_gb")
    if isinstance(sh, (int,float)) and isinstance(base, (int,float)) and base >= 0:
        # Credit at most the observed two-slot staging footprint. An elevated
        # initial reading or an oversized baseline must not conceal early spill.
        allowed = min(base, 1.10)
        if isinstance(initial, (int,float)):
            allowed = min(allowed, max(0,base-initial) + 0.10)
        growth = max(sh, base, initial or 0) - allowed
        if growth > 0.5:
            return f"suspected shared-memory spill (+{growth:.2f} GiB)"
    elif isinstance(sh, (int, float)) and sh > SPILL_REJECT_GB:
        return f"shared-memory spill {sh:.2f} GiB"
    if history and rec.get("total_s") and rec.get("tokens"):
        best = [h.get("total_s") for h in history if h.get("ok") and h.get("tokens") == rec["tokens"]
                and (h.get("steps") or 4) == (rec.get("steps") or 4) and h.get("total_s")
                and h.get("key") == rec.get("key") and not h.get("rejected")]     # same knobs only
        if best and rec["total_s"] > REGRESSION * min(best):
            return f"regression: {rec['total_s']} s > {REGRESSION} x best {min(best)} s"
    return None


def rejected_keys(history: list[dict], tokens: int, steps: int = 4) -> dict[str, str]:
    """config key -> reason, for same-size configs whose EVERY record hit OOM / severe spill / regression / failure.
    A key with at least one clean run stays selectable (the key does not capture background load: the same knobs
    ran 173.9 s clean and 268.5 s with 1.8 GiB of other apps' VRAM); its bad records are dropped individually."""
    bad, good = {}, set()
    rows = [h for h in history if h.get("tokens") == tokens and (h.get("steps") or 4) == steps]
    for h in rows:
        if not h.get("key"):
            continue
        why = h.get("rejected") or rejection(h, rows)
        if why:
            bad.setdefault(h["key"], why)
        elif h.get("ok"):
            good.add(h["key"])
    return {k: v for k, v in bad.items() if k not in good}


def clean_rows(history: list[dict], tokens: int, steps: int = 4) -> list[dict]:
    """Same-size successful records minus individually rejected ones."""
    rows = [h for h in history if h.get("tokens") == tokens and (h.get("steps") or 4) == steps]
    return [r for r in same_size(history, tokens, steps) if not (r.get("rejected") or rejection(r, rows))]


def best_vae_tile(history: list[dict], width: int, height: int, kind: str = "decode",
                  dtype: str = "fp32") -> dict | None:
    """Fastest MEASURED tile geometry for this frame size (successful attempts only; None when fewer than two
    geometries were measured: one data point is not a comparison)."""
    best = {}
    for h in history:
        if h.get("width") != width or h.get("height") != height:
            continue
        for v in h.get("vae") or []:
            if v.get("kind") != kind or not v.get("ok") or not v.get("s") or (v.get("dtype") or "fp32") != dtype:
                continue
            per = v["s"] / max(h.get("frames") or 1, 1)
            if v["tile"] not in best or per < best[v["tile"]]["s_per_frame"]:
                best[v["tile"]] = {"tile": v["tile"], "s_per_frame": round(per, 3), "s": v["s"],
                                   "frames": h.get("frames"), "tiling": v.get("tiling")}
    if len(best) < 2:
        return None
    return min(best.values(), key=lambda b: b["s_per_frame"])


_PEAK_RE = None


def denoise_peak_from_log(log_path: Path) -> float | None:
    """V17.1 backfill: the "(peak X)" suffix of the last "Step N/N done" log line is max_memory_allocated
    since step 1 (reset there), i.e. the MEASURED denoise-only peak in GiB. None when not found."""
    import re

    global _PEAK_RE
    if _PEAK_RE is None:
        _PEAK_RE = re.compile(r"Step (\d+)/(\d+) done .*\(peak ([0-9.]+)\)")
    try:
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    best = None
    for m in _PEAK_RE.finditer(text):
        v = float(m.group(3))
        best = v if best is None else max(best, v)
    return best


def denoise_peak(row: dict) -> float | None:
    """Measured denoise-only peak allocated for a history row (record field, else its bench log)."""
    v = row.get("peak_denoise_alloc_gb")
    if v:
        return float(v)
    folder, engine = row.get("bench_folder"), row.get("engine")
    if not folder or not engine:
        return None
    d = Path(folder)
    if not d.is_absolute():
        d = NOVA / d
    for log_path in sorted(d.glob(f"*-{engine}-r*.log")):
        v = denoise_peak_from_log(log_path)
        if v:
            row["peak_denoise_alloc_gb"] = v
            return v
    return None


# lifecycle state -> history stage keys that measured it (seconds), in wan_video's stage names
_PRIOR_KEYS = {"LOADING_TEXT_ENCODER": ("text_encoder",), "LOADING_VAE": ("vae_load",),
               "LOADING_HIGH_EXPERT": ("load_high",), "VAE_ENCODING": ("vae_encode",),
               "SWITCHING_EXPERTS": ("swap_experts",), "VAE_DECODING": ("vae_decode", "free_experts"),
               "VIDEO_ENCODING": ("mp4_encode",)}


def stage_priors(width: int, height: int, frames: int, steps: int = 4, history: list[dict] | None = None,
                 key: str | None = None) -> dict:
    """V16.2: per-stage second priors for the live ETA from MEASURED same-size history (median per stage),
    else scaled from the nearest measured size (tokens ratio), else analytic. Returns
    {"priors": {state: s, "step_high": s, "step_low": s}, "basis": str, "spread": rel_err}."""
    tokens = latent_tokens(width, height, frames)
    rows = [r for r in (history or []) if r.get("ok") and r.get("tokens") and (r.get("steps") or 4) == steps]
    same = [r for r in rows if r["tokens"] == tokens]
    if key:
        exact = [r for r in same if r.get("key") == key]
        if exact:
            same = exact
    scale, basis, spread = 1.0, "", 0.25
    use = same
    if same:
        basis = f"measured, {len(same)} run(s) at this size"
        spread = 0.15
    elif rows:
        near = min(rows, key=lambda r: abs(r["tokens"] - tokens))
        use = [r for r in rows if r["tokens"] == near["tokens"]]
        scale = tokens / near["tokens"]
        basis = f"scaled from {len(use)} measured run(s) at {near['tokens']} tokens (x{scale:.2f})"
        spread = 0.35
    pri: dict = {}
    if use:
        def med(vals):
            vals = sorted(v for v in vals if isinstance(v, (int, float)) and v > 0)
            return statistics.median(vals) if vals else None

        legacy = {"VAE_ENCODING": "vae_encode_s", "VAE_DECODING": "vae_decode_s"}
        for state, keys in _PRIOR_KEYS.items():
            vals = []
            for r in use:
                st = r.get("stage_s") or {}
                got = [st.get(k) for k in keys if isinstance(st.get(k), (int, float))]
                if got:
                    vals.append(sum(got))
                elif state in legacy and r.get(legacy[state]):
                    vals.append(r[legacy[state]])
            v = med(vals)
            if v:
                # VAE work scales ~linearly with pixels; model/encoder loads do not depend on the size
                pri[state] = round(v * (scale if state in ("VAE_ENCODING", "VAE_DECODING") else 1.0), 2)
        for r in use:
            st = r.get("step_s") or []
            if len(st) >= 2:
                half = max(len(st) // 2, 1)
                pri.setdefault("_hi", []).extend(st[:half])
                pri.setdefault("_lo", []).extend(st[half:])
        hi, lo = pri.pop("_hi", []), pri.pop("_lo", [])
        step_scale = scale ** 1.3 if scale != 1.0 else 1.0       # attention part is super-linear in tokens
        if hi:
            pri["step_high"] = round(statistics.median(hi) * step_scale, 2)
        if lo:
            pri["step_low"] = round(statistics.median(lo) * step_scale, 2)
    if "step_high" not in pri:
        est = estimate_time(width, height, frames, steps, history)
        if est.get("seconds"):
            per = 0.6 * est["seconds"] / max(steps, 1)
            pri["step_high"] = pri["step_low"] = round(per, 1)
            basis = basis or est["basis"]
            spread = max(spread, 0.5)
    # fallbacks for stages older history did not record separately: seconds read from the 2026-12-20 00:23
    # V15 auto log (high expert load 00:23:42->00:23:46, boundary->low ready 00:25:02->00:25:08)
    for state, default in (("VIDEO_ENCODING", 2.0), ("SAVING", 0.5), ("LOADING_VAE", 1.0),
                           ("LOADING_HIGH_EXPERT", 5.0), ("SWITCHING_EXPERTS", 2.5), ("LOADING_LOW_EXPERT", 4.0),
                           ("ENCODING_PROMPT", 1.0)):
        pri.setdefault(state, default)
    return {"priors": pri, "basis": basis or "no measured history (analytic)", "spread": spread}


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
              cuda: bool = True, phys_budget_gb: float | None = None) -> dict:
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
    history = [r for r in history if r.get("temporal","dense") == "dense" and r.get("interpolate",1)==1]
    rejected = rejected_keys(history, tokens, steps)
    rows = [r for r in clean_rows(history, tokens, steps) if r.get("key") not in rejected]
    ev, notes = [], []
    k = {"speed_profile": "auto", "quality_pref": pref, "tokens": tokens}
    if rejected:
        k["rejected"] = rejected
        notes.append(f"{len(rejected)} configuration(s) at this size excluded (OOM / shared spill / regression)")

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
    denoise_peaks = []
    if rows:
        # V17.1: residency needs the DENOISE peak (the overall peak is the VAE encode, which runs before step 1
        # while no block is resident yet); fall back to the overall peak only when nothing better exists.
        denoise_peaks = [(denoise_peak(r), r.get("resident") or 0) for r in rows]
        denoise_peaks = [(p, n) for p, n in denoise_peaks if p]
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
    if k["weight_stream"] == "custom" and pref != "exact" and denoise_peaks:
        peak, n_res = max(denoise_peaks)
        rp = wan_residency.plan_residency_measured(budget, 0.356, 40, peak, resident_in_peak=n_res,
                                                   phys_budget_gb=phys_budget_gb)
        ev.append(f"measured denoise peak {peak} GiB at this size used for residency")
        k["resident_blocks"] = 0          # applied after step 1 by the adaptive rebalancer (VAE parked by then)
        k["resident_target"] = rp.resident
        k["stream_slots"] = rp.slots
        k["residency"] = "adaptive"
        k["prefetch"] = rp.prefetch
        k["residency_plan"] = rp.as_dict()
    elif k["weight_stream"] == "custom" and pref != "exact":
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

    # V18.1: automatic promotion caused an OOM after step 3 on the RTX 4060
    # (20261220-014702). Keep the proven streaming path by default; the
    # explicit --residency adaptive flag can opt in to guarded experiments.
    if k["weight_stream"] == "custom":
        k.update(resident_blocks=0, stream_slots=2, residency="off", prefetch=1)
        k.pop("resident_target", None)
        notes.append("GPU block residency is experimental after V18 OOM; default is streaming only")

    # VAE
    if pref == "fast":
        room = budget if phys_budget_gb is None else min(budget, phys_budget_gb)
        # V19.1: "auto" (fewest tiles that fit the ALLOCATED estimate) chose 480x480 at 832x480 and decoded in
        # 86-115 s; "measured" fits the RESERVED estimate into physically free VRAM. A tile geometry measured
        # faster at this exact frame size (>= 2 geometries compared) wins over both.
        vb = best_vae_tile(history, width, height, "decode")
        if vb and vb.get("tiling"):
            k["vae_tiling"] = vb["tile"]
            ev.append(f"VAE decode tiles {vb['tile']} measured fastest at {width}x{height} "
                      f"({vb['s_per_frame']} s/frame)")
        else:
            k["vae_tiling"] = "measured"
        vp = wan_vae.tile_plan(width, height, "measured", max(room - 1.6, 1.0))   # streamer (~1.1 GiB) + margin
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
    pr = sub.add_parser("priors")
    pr.add_argument("--width", type=int, default=832)
    pr.add_argument("--height", type=int, default=480)
    pr.add_argument("--frames", type=int, default=49)
    pr.add_argument("--steps", type=int, default=4)
    s = sub.add_parser("show")
    s.add_argument("--last", type=int, default=20)
    a = p.parse_args(argv)
    if a.cmd == "recommend":
        rec = recommend(a.width, a.height, a.frames, a.steps, a.pref, budget_gb=a.budget_gb,
                        ram_avail_gb=a.ram_avail_gb, history=load())
        print(json.dumps(rec, indent=1, ensure_ascii=False))
    elif a.cmd == "priors":
        print(json.dumps(stage_priors(a.width, a.height, a.frames, a.steps, load()), indent=1))
        for h in load():
            if h.get("engine"):
                print(f"{h.get('width')}x{h.get('height')}x{h.get('frames')} {h.get('engine')}: denoise peak "
                      f"{denoise_peak(h)} GiB (measured, from the record or its bench log)")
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
