# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch", "torchvision", "transformers>=5.17", "accelerate", "peft",
#   "pillow", "safetensors", "sentencepiece", "protobuf", "ftfy", "scipy", "psutil",
#   "imageio", "imageio-ffmpeg", "comfy-kitchen>=0.2.41",
#   "diffusers @ git+https://github.com/huggingface/diffusers.git@3a37ebf233d96432fbc3b56217059329255f3b06",
# ]
# [tool.uv.sources]
# torch = { index = "pytorch" }
# torchvision = { index = "pytorch" }
# [[tool.uv.index]]
# name = "pytorch"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
"""Round V10: Nova video benchmark suite (Wan 2.2 I2V A14B, LightX2V 4 steps).

  python tools\\wan_bench.py                      dry run (DEFAULT): plan, VRAM and time ESTIMATES only,
                                                   nothing is loaded, nothing touches the GPU
  python tools\\wan_bench.py --run --cases 1      really runs case 1 with both engines (loads the model!)
  python tools\\wan_bench.py --compare DIR [DIR..] recompute the comparison report (several folders: runs with
                                                   identical inputs are compared across folders)
  python tools\\wan_bench.py --run --cases 3 --engines A,B --reference-dir DIR
                                                   run A and B and compare them with the runs in DIR too

Round V11-V15 (2026-12-19): presets for the new profiles (quality, balanced, turbo-fp8,
optimized-custom-cudnn, optimized-custom-cudnn-fp8, optimized-custom-sage-fp8, optimized-custom-resident,
optimized-auto); REPORT.md uses "baseline" as reference, else "optimized", else the first stable run
(--reference LABEL overrides); it adds SSIM, PSNR, latency, throughput, peak VRAM/RAM, real time saved,
FP8 GEMM counts and fallbacks. Engine labels include extra flags, so runs that differ only by
--attention/--fp8-matmul are no longer mixed up.

Every case runs in its own process (cold start: experts read from disk, CUDA context new). With
--repeat 2 the second run of a case is the "warm start" (checkpoint files in the Windows file cache).
Identical for all runs: input image, prompt, negative prompt, seed, checkpoints, LightX2V settings,
scheduler, FPS and number of inference steps. Only the engine flags differ.

Outputs in outputs\\wan\\bench\\<timestamp>\\: per run the mp4, .json meta, .perf.jsonl/.perf.md, latents;
results.jsonl and REPORT.md with measured numbers and baseline-vs-optimized comparisons:
latent MSE / cosine / PSNR, decoded-frame PSNR, temporal consistency (mean absolute frame-to-frame
difference) and its change. Estimates are labelled ESTIMATE; everything else is MEASURED.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

NOVA = Path(__file__).resolve().parents[1]
TOOLS = NOVA / "tools"
sys.path.insert(0, str(TOOLS))

CASES = {  # all sizes multiples of 16, frames 4k+1 (Wan requirements)
    1: (416, 240, 17),
    2: (832, 480, 17),
    3: (832, 480, 49),
    4: (832, 480, 81),
    5: (1280, 720, 49),
    6: (1280, 720, 81),
}
ENGINES = {
    "baseline": ["--engine", "baseline"],
    "optimized": ["--engine", "optimized"],
    "optimized-custom-stream": ["--engine", "optimized", "--weight-stream", "custom"],
    "optimized-cudnn": ["--engine", "optimized", "--attention", "cudnn"],
    "optimized-sage": ["--engine", "optimized", "--attention", "sage", "--allow-approximate"],   # approximate
    "optimized-fp8mm": ["--engine", "optimized", "--fp8-matmul"],                                # approximate
    "optimized-fbcache": ["--engine", "optimized", "--step-cache", "fbcache:0.05"],              # approximate
    # ---- Round V11-V15 presets
    "quality": ["--speed-profile", "quality"],
    "balanced": ["--speed-profile", "balanced"],
    "turbo-fp8": ["--speed-profile", "turbo-fp8", "--fp8-audit"],                                # approximate
    "optimized-custom-cudnn": ["--engine", "optimized", "--weight-stream", "custom", "--attention", "cudnn"],
    "optimized-custom-cudnn-fp8": ["--engine", "optimized", "--weight-stream", "custom", "--attention", "cudnn",
                                   "--fp8-matmul", "--allow-approximate", "--fp8-audit"],         # approximate
    "optimized-custom-sage-fp8": ["--engine", "optimized", "--weight-stream", "custom", "--attention", "sage",
                                  "--fp8-matmul", "--allow-approximate", "--fp8-audit"],          # approximate
    "optimized-custom-resident": ["--engine", "optimized", "--weight-stream", "custom", "--attention", "cudnn",
                                  "--resident-blocks", "auto", "--residency", "adaptive", "--expert-release", "eager"],
    "optimized-auto": ["--speed-profile", "auto", "--quality-pref", "fast", "--fp8-audit"],     # approximate
}
APPROXIMATE_ENGINES = {"optimized-sage", "optimized-fp8mm", "optimized-fbcache", "turbo-fp8", "optimized-custom-cudnn-fp8",
                       "optimized-custom-sage-fp8", "optimized-auto"}
REFERENCE_ORDER = ("baseline", "optimized", "quality")
DEFAULT_PROMPT = ("A small chrome robot on a desk slowly turns its head, its cyan eyes blink, soft studio light, "
                  "gentle camera push-in")
UV = ["uv", "run", "--no-project", "--python", "3.12", "--script"]

# ---------------------------------------------------------------- estimates (ANALYTIC, not measured)
DIM, FFN, BLOCKS = 5120, 13824, 40
TFLOPS_BF16_DENSE = 30.0      # RTX 4060 tensor BF16 with FP32 accumulate, spec-sheet derived
EFF_LINEAR, EFF_ATTN = 0.70, 0.50


def estimate(w, h, f, steps=4):
    import wan_vram

    L = wan_vram.latent_tokens(w, h, f)
    linear = 2 * L * (6 * DIM * DIM + 2 * DIM * FFN) * BLOCKS           # self q,k,v,o + cross q,o + FFN
    attn = 4.0 * L * L * DIM * BLOCKS
    t_lin = linear / (TFLOPS_BF16_DENSE * 1e12 * EFF_LINEAR)
    t_att = attn / (TFLOPS_BF16_DENSE * 1e12 * EFF_ATTN)
    weights_per_step = 14.55e9 + 1.25e9                                  # FP8 expert + LoRA over PCIe
    t_pcie = weights_per_step / 12e9                                     # PCIe 4.0 x8, pinned, ~12 GB/s
    return {"tokens": L, "tflop_per_step": round((linear + attn) / 1e12, 1),
            "attn_share": round(attn / (linear + attn), 2),
            "est_s_per_step": round(t_lin + t_att, 1), "est_pcie_s_per_step": round(t_pcie, 2),
            "est_denoise_min": round(steps * (t_lin + t_att) / 60, 1)}


# ---------------------------------------------------------------- metrics (MEASURED on outputs)
def latent_metrics(a, b) -> dict:
    import torch

    a, b = a.double().flatten(), b.double().flatten()       # FP64: FP32 sums over ~5M values drifted to 0.9999
    mse = torch.mean((a - b) ** 2).item()
    peak = max(a.abs().max().item(), 1e-8)
    cos = 1.0 if mse == 0 else torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    return {"latent_mse": mse, "latent_cos": cos,
            "latent_psnr_db": (99.0 if mse == 0 else 10 * math.log10(peak ** 2 / mse)),
            "latent_max_abs": (a - b).abs().max().item()}


def read_video(path):
    import imageio.v3 as iio
    import numpy as np

    return np.asarray(iio.imread(str(path))).astype("float32")      # [T, H, W, 3]


def video_metrics(a_path, b_path) -> dict:
    import numpy as np

    a, b = read_video(a_path), read_video(b_path)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    mse = float(np.mean((a - b) ** 2))
    psnr = 99.0 if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)
    ta = float(np.mean(np.abs(np.diff(a, axis=0)))) if n > 1 else 0.0
    tb = float(np.mean(np.abs(np.diff(b, axis=0)))) if n > 1 else 0.0
    return {"frames_compared": n, "video_psnr_db": round(psnr, 2), "temporal_mad_a": round(ta, 3),
            "temporal_mad_b": round(tb, 3), "temporal_mad_change_pct": round(100 * (tb - ta) / max(ta, 1e-6), 2)}


def _luma(frames):
    return frames[..., 0] * 0.299 + frames[..., 1] * 0.587 + frames[..., 2] * 0.114


def _blur(x, sigma=1.5):
    """Gaussian blur over the two spatial axes (scipy), box blur fallback (numpy only)."""
    import numpy as np

    try:
        from scipy.ndimage import gaussian_filter

        return gaussian_filter(x, sigma=(0, sigma, sigma), truncate=3.5)
    except Exception:
        k = 7
        pad = np.pad(x, ((0, 0), (k // 2, k // 2), (k // 2, k // 2)), mode="reflect")
        c = pad.cumsum(1).cumsum(2)
        c = np.pad(c, ((0, 0), (1, 0), (1, 0)))
        return (c[:, k:, k:] - c[:, :-k, k:] - c[:, k:, :-k] + c[:, :-k, :-k]) / (k * k)


def ssim_frames(a, b) -> float:
    """Mean SSIM (Wang et al. 2004, Gaussian sigma 1.5, K1 0.01, K2 0.03, L 255) on luma, over all frames.
    a, b: float arrays [T, H, W, 3] in 0..255."""
    import numpy as np

    x, y = _luma(np.asarray(a, dtype=np.float64)), _luma(np.asarray(b, dtype=np.float64))
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx, my = _blur(x), _blur(y)
    sxx = _blur(x * x) - mx * mx
    syy = _blur(y * y) - my * my
    sxy = _blur(x * y) - mx * my
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(s.mean())


def quality_metrics(a_path, b_path) -> dict:
    """PSNR (all channels) and SSIM (luma) between two videos, frame by frame (MEASURED)."""
    import numpy as np

    a, b = read_video(a_path), read_video(b_path)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    if a.shape != b.shape:
        return {"error": f"frame size differs {a.shape} vs {b.shape}"}
    mse = float(np.mean((a - b) ** 2))
    out = {"frames_compared": n, "video_psnr_db": round(99.0 if mse == 0 else 10 * math.log10(255.0 ** 2 / mse), 2),
           "ssim": round(1.0 if mse == 0 else ssim_frames(a, b), 6), "identical": mse == 0}
    ta = float(np.mean(np.abs(np.diff(a, axis=0)))) if n > 1 else 0.0
    tb = float(np.mean(np.abs(np.diff(b, axis=0)))) if n > 1 else 0.0
    out["temporal_mad_change_pct"] = round(100 * (tb - ta) / max(ta, 1e-6), 2)
    return out


def temporal_stats(path) -> dict:
    import numpy as np

    v = read_video(path)
    d = np.abs(np.diff(v, axis=0)).mean(axis=(1, 2, 3)) if len(v) > 1 else np.zeros(1)
    return {"frames": len(v), "temporal_mad": round(float(d.mean()), 3), "temporal_mad_max": round(float(d.max()), 3),
            "flicker_index": round(float(np.std(d) / max(d.mean(), 1e-6)), 3)}


# ---------------------------------------------------------------- run
def run_one(folder: Path, case: int, engine: str, rep: int, a, extra) -> dict:
    w, h, f = CASES[case]
    name = f"c{case}-{w}x{h}x{f}-{engine}-r{rep}"
    out = folder / f"{name}.mp4"
    lat = folder / f"{name}.latents.pt"
    cmd = ([a.python, str(TOOLS / "wan_video.py")] if a.python else [*UV, str(TOOLS / "wan_video.py")]) + [
        "--image", a.image, "--prompt-file", str(folder / "prompt.txt"), "--negative", a.negative,
        "--width", str(w), "--height", str(h), "--frames", str(f), "--fps", str(a.fps), "--seed", str(a.seed),
        "--out", str(out), "--save-latents", str(lat), "--profile", a.profile, *ENGINES[engine], *extra]
    env = dict(os.environ, WAN_NO_OPEN="1", HF_HUB_OFFLINE="1",
               UV_CACHE_DIR=os.environ.get("UV_CACHE_DIR", str(NOVA / ".omni-cache")))
    print(f"\n=== {name} ===\n{' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    with open(folder / f"{name}.log", "w", encoding="utf-8") as logf:
        code = subprocess.call(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    wall = time.perf_counter() - t0
    rec = {"case": case, "engine": engine, "rep": rep, "width": w, "height": h, "frames": f, "exit": code,
           "wall_s": round(wall, 1), "out": str(out), "latents": str(lat)}
    meta_p = out.with_suffix(".json")
    if meta_p.is_file():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        rec.update({k: meta.get(k) for k in ("total_seconds", "time_to_first_step", "step_seconds",
                                             "peak_vram_alloc_gb", "peak_vram_reserved_gb", "attention",
                                             "video_encoder_used", "speed_profile", "fallbacks", "resolved",
                                             "expert_release", "vae_runs", "streamer")})
        fp8 = meta.get("fp8") or {}
        rec["fp8"] = {k: fp8.get(k) for k in ("mode", "fp8_gemm", "bf16_fallback", "bf16_dequant", "reasons",
                                               "fp8_share", "audit")} if fp8 else None
        rec["attention_stats"] = meta.get("attention_stats")
    perf = Path(str(out.with_suffix("")) + ".perf.jsonl")
    if perf.is_file():
        for line in perf.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("type") == "summary":
                rec["stages"] = {k: v.get("host_s") for k, v in (r.get("stages") or {}).items()}
                rec["peaks"] = r.get("peaks")
                rec["counters"] = r.get("counters")
                rec["blocks"] = r.get("blocks")
                rec["flags"] = r.get("flags")
                steps = r.get("steps") or []
                hi = [s["host_s"] for s in steps if s.get("expert") == "high"]
                lo = [s["host_s"] for s in steps if s.get("expert") == "low"]
                rec["high_expert_s"] = round(sum(hi), 1) if hi else None
                rec["low_expert_s"] = round(sum(lo), 1) if lo else None
    if out.is_file():
        try:
            rec["temporal"] = temporal_stats(out)
        except Exception as error:
            rec["temporal_error"] = str(error)
    rec["stable"] = code == 0 and out.is_file()
    print(json.dumps({k: rec.get(k) for k in ("exit", "wall_s", "total_seconds", "step_seconds",
                                               "peak_vram_alloc_gb")}), flush=True)
    return rec


def _load_folder(folder: Path) -> list[dict]:
    folder = Path(folder)
    res = folder / "results.jsonl"
    if not res.is_file():
        return []
    try:
        settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        settings = {}
    try:
        prompt = (folder / "prompt.txt").read_text(encoding="utf-8").strip()
    except OSError:
        prompt = settings.get("prompt", "")
    extra = [x for x in (settings.get("extra") or []) if x != "--"]
    recs = []
    for line in res.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        r["folder"] = str(folder)
        r["label"] = r["engine"] + ("" if not extra else " " + " ".join(extra))
        r["inputs"] = (r.get("width"), r.get("height"), r.get("frames"), settings.get("seed"),
                       str(settings.get("image", "")).lower(), prompt, settings.get("fps"))
        recs.append(r)
    return recs


def pick_reference(recs: list[dict], wanted: str = "") -> dict | None:
    stable = [r for r in recs if r.get("stable") and r.get("rep", 1) == 1]
    if wanted:
        for r in stable:
            if r["label"] == wanted or r["engine"] == wanted:
                return r
    for name in REFERENCE_ORDER:
        for r in stable:
            if r["label"] == name:          # the plain preset, no extra flags
                return r
    return stable[0] if stable else None


def compare(folders, reference: str = "", out_folder: Path | None = None) -> str:
    import torch

    if isinstance(folders, (str, Path)):
        folders = [folders]
    folders = [Path(f) for f in folders]
    out_folder = Path(out_folder or folders[0])
    recs = []
    for f in folders:
        recs.extend(_load_folder(f))
    labels = {}
    for r in recs:
        labels.setdefault(r["label"], set()).add(r["folder"])
    for r in recs:
        if len(folders) > 1 and len(labels[r["label"]]) > 1:
            r["label"] = f"{r['label']} @{Path(r['folder']).name}"
    lines = ["# Nova video benchmark report", "", "Folders: " + ", ".join(str(f) for f in folders), "",
             "All numbers in this report are MEASURED by these runs unless a column says ESTIMATE. "
             "Approximate engines: " + ", ".join(sorted(APPROXIMATE_ENGINES)) + ".", "",
             "| Case | Engine | Rep | OK | Total s | 1st step s | s/step | High s | Low s | VAE enc s | VAE dec s | "
             "Peak alloc GiB | Peak reserved GiB | Peak shared GiB | Peak RSS GiB | Temporal MAD |",
             "|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in recs:
        st = r.get("stages") or {}
        pk = r.get("peaks") or {}
        lines.append(f"| {r['case']} {r['width']}x{r['height']}x{r['frames']} | {r['label']} | {r['rep']} | "
                     f"{'yes' if r.get('stable') else 'NO'} | {r.get('total_seconds')} | {r.get('time_to_first_step')} | "
                     f"{r.get('step_seconds')} | {r.get('high_expert_s')} | {r.get('low_expert_s')} | "
                     f"{st.get('vae_encode')} | {st.get('vae_decode')} | {r.get('peak_vram_alloc_gb')} | "
                     f"{r.get('peak_vram_reserved_gb', '')} | {pk.get('gpu_shared_gb')} | {pk.get('rss_gb')} | "
                     f"{(r.get('temporal') or {}).get('temporal_mad')} |")
    groups = {}
    for r in recs:
        groups.setdefault(r["inputs"], []).append(r)
    lines += ["", "## Comparison against the reference (same inputs: size, frames, seed, image, prompt, fps)", "",
              "Reference = 'baseline' if present, else 'optimized', else 'quality', else the first stable run "
              "(override with --reference). Saved = reference total - run total (MEASURED wall time inside the "
              "engine). Throughput = output frames per second of total time; denoise tokens*steps per second.", "",
              "| Inputs | Reference | Engine | Total s | Saved s | Saved % | Speedup | Denoise tok*step/s | "
              "Frames/s | SSIM | Video PSNR dB | Latent cos | Latent PSNR dB | Temporal MAD change % | Peak alloc GiB | "
              "Peak RSS GiB |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    extras = []
    for key, rows in groups.items():
        ref = pick_reference(rows, reference)
        if ref is None:
            continue
        w, h, f = key[0], key[1], key[2]
        tokens = ((f - 1) // 4 + 1) * (h // 16) * (w // 16)
        for r in rows:
            if r is ref or r.get("rep", 1) != 1 or not r.get("stable") or not r.get("total_seconds"):
                continue
            row = {}
            try:
                row.update(latent_metrics(torch.load(ref["latents"]), torch.load(r["latents"])))
            except Exception as error:
                row["latent_error"] = str(error)
            try:
                row.update(quality_metrics(ref["out"], r["out"]))
            except Exception as error:
                row["video_error"] = str(error)
            saved = (ref.get("total_seconds") or 0) - r["total_seconds"]
            pct = 100 * saved / ref["total_seconds"] if ref.get("total_seconds") else None
            sp = ref["total_seconds"] / r["total_seconds"] if ref.get("total_seconds") else None
            den = (r.get("stages") or {}).get("denoise_total")
            steps = len(r.get("step_seconds") or []) or 4
            lines.append(
                f"| {w}x{h}x{f} | {ref['label']} | {r['label']} | {r['total_seconds']} | {round(saved, 1)} | "
                f"{pct is not None and round(pct, 1)} | {sp and round(sp, 3)} | "
                f"{den and round(tokens * steps / den, 1)} | {round(f / r['total_seconds'], 4)} | {row.get('ssim')} | "
                f"{row.get('video_psnr_db')} | {row.get('latent_cos') is not None and round(row['latent_cos'], 6)} | "
                f"{row.get('latent_psnr_db') is not None and round(row['latent_psnr_db'], 1)} | "
                f"{row.get('temporal_mad_change_pct')} | {r.get('peak_vram_alloc_gb')} | "
                f"{(r.get('peaks') or {}).get('rss_gb')} |")
            if row.get("latent_error") or row.get("video_error"):
                extras.append(f"- {r['label']}: {row.get('latent_error') or ''} {row.get('video_error') or ''}")
    lines += ["", "## Engine internals (MEASURED counters)", "",
              "| Engine | Profile | FP8 GEMM | BF16 fallback (reasons) | FP8 kernel audit | Attention calls / fallbacks | "
              "Streamer H2D GiB, resident | Expert release | VAE plans | Fallbacks |",
              "|---|---|---:|---|---|---|---|---|---|---|"]
    for r in recs:
        fp8 = r.get("fp8") or {}
        aud = fp8.get("audit") or {}
        att = r.get("attention_stats") or {}
        stm = r.get("streamer") or {}
        stm_txt = "; ".join(f"{k}: {v.get('h2d_gib')} GiB, res {v.get('resident')}" for k, v in stm.items()) if stm else ""
        rel = r.get("expert_release") or []
        rel_txt = "; ".join(f"{x.get('when')}: +{x.get('ram_avail_gain_gb')} GB" for x in rel) if rel else ""
        vae = r.get("vae_runs") or []
        vae_txt = "; ".join(f"{v.get('kind')} {(v.get('plan') or {}).get('tile_h')}x{(v.get('plan') or {}).get('tile_w')}"
                            f"/{(v.get('plan') or {}).get('tiles')}t" for v in vae) if vae else ""
        lines.append(f"| {r['label']} | {r.get('speed_profile') or ''} | {fp8.get('fp8_gemm', '')} | "
                     f"{fp8.get('bf16_fallback', '')} {fp8.get('reasons') or ''} | "
                     f"{'' if not aud else ('FP8 kernel' if aud.get('fp8_tensor_core_kernel') else 'no FP8 kernel name')} | "
                     f"{att.get('calls', '')} / {att.get('fallback_calls', '')} | {stm_txt} | {rel_txt} | {vae_txt} | "
                     f"{len(r.get('fallbacks') or [])} |")
    if extras:
        lines += ["", "## Metric errors", ""] + extras
    text = "\n".join(lines) + "\n"
    (out_folder / "REPORT.md").write_text(text, encoding="utf-8")
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="store_true", help="REALLY run (loads Wan A14B; default is a dry run)")
    p.add_argument("--cases", default="1,2,3,4,5,6")
    p.add_argument("--engines", default="baseline,optimized", help=f"comma list of {list(ENGINES)}")
    p.add_argument("--repeat", type=int, default=1, help="2 = also measure a warm start")
    p.add_argument("--image", default=str(NOVA / "outputs" / "multimodal" / "media" / "20261218" / "1218-101147-747a.png"))
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--negative", default=None)
    p.add_argument("--seed", type=int, default=2063618450)
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--profile", default="light", choices=("light", "detailed"))
    p.add_argument("--python", default="", help="python.exe of an existing video env (skips uv)")
    p.add_argument("--compare", nargs="*", default=None,
                   help="only rebuild REPORT.md of these bench folders (written into the first one)")
    p.add_argument("--reference", default="", help="label of the reference engine (default: baseline > optimized)")
    p.add_argument("--reference-dir", nargs="*", default=[],
                   help="also compare against the runs in these earlier bench folders (same inputs only)")
    p.add_argument("--stop-on-failure", action="store_true")
    a, extra = p.parse_known_args()
    extra = [x for x in extra if x != "--"]
    if a.compare:
        print(compare([Path(x) for x in a.compare], a.reference))
        return
    import wan_video as wv

    a.negative = a.negative or wv.DEFAULT_NEGATIVE
    cases = [int(c) for c in a.cases.split(",") if c.strip()]
    engines = [e.strip() for e in a.engines.split(",") if e.strip()]
    for e in engines:
        if e not in ENGINES:
            raise SystemExit(f"unknown engine {e}; choose from {list(ENGINES)}")
    print("Nova video benchmark plan (ESTIMATES, nothing loaded):")
    import wan_vram

    for c in cases:
        w, h, f = CASES[c]
        est = estimate(w, h, f)
        pl = wan_vram.plan(w, h, f, budget_gb=6.0)
        print(f"  case {c}: {w}x{h}x{f} -> {est['tokens']} tokens, {est['tflop_per_step']} TFLOP/step "
              f"(attention {int(est['attn_share'] * 100)} %), ESTIMATE {est['est_s_per_step']} s/step, "
              f"denoise ~{est['est_denoise_min']} min; VRAM ESTIMATE optimized {pl.est_peak_gb} GiB "
              f"(chunk {pl.chunk}) vs stock block {pl.baseline_peak_gb} GiB at a 6.0 GiB budget")
    print(f"  engines: {engines}; repeats: {a.repeat}; image: {a.image}; seed {a.seed}")
    if not a.run:
        print("\nDry run only. Add --run to execute (this loads the 14.5 GB Wan experts on the GPU).")
        return
    if not Path(a.image).is_file():
        raise SystemExit(f"input image not found: {a.image}")
    folder = NOVA / "outputs" / "wan" / "bench" / time.strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "prompt.txt").write_text(a.prompt, encoding="utf-8")
    (folder / "settings.json").write_text(json.dumps({**vars(a), "extra": extra, "cases": cases, "engines": engines},
                                                     indent=1, ensure_ascii=False), encoding="utf-8")
    with open(folder / "results.jsonl", "a", encoding="utf-8") as res:
        for c in cases:
            for rep in range(1, a.repeat + 1):
                for e in engines:
                    rec = run_one(folder, c, e, rep, a, extra)
                    res.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    res.flush()
                    if not rec["stable"] and a.stop_on_failure:
                        print("Stopping: a run failed (see its .log)")
                        print(compare([folder, *a.reference_dir], a.reference, folder))
                        return
    print(compare([folder, *a.reference_dir], a.reference, folder))


if __name__ == "__main__":
    main()
