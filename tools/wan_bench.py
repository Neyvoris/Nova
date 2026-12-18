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
  python tools\\wan_bench.py --compare DIR         recompute the comparison report of an earlier run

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
}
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

    a, b = a.float().flatten(), b.float().flatten()
    mse = torch.mean((a - b) ** 2).item()
    peak = max(a.abs().max().item(), 1e-8)
    return {"latent_mse": mse, "latent_cos": torch.nn.functional.cosine_similarity(a, b, dim=0).item(),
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
                                             "peak_vram_alloc_gb", "attention", "video_encoder_used")})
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


def compare(folder: Path) -> str:
    import torch

    recs = [json.loads(x) for x in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    lines = ["# Nova video benchmark report", "", f"Folder: {folder}", "",
             "All numbers in this report are MEASURED by this run unless a column says ESTIMATE.", "",
             "| Case | Engine | Rep | OK | Total s | 1st step s | s/step | High s | Low s | VAE dec s | Peak alloc GiB | "
             "Peak shared GiB | Peak RSS GiB | Temporal MAD |",
             "|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in recs:
        st = r.get("stages") or {}
        pk = r.get("peaks") or {}
        lines.append(f"| {r['case']} {r['width']}x{r['height']}x{r['frames']} | {r['engine']} | {r['rep']} | "
                     f"{'yes' if r.get('stable') else 'NO'} | {r.get('total_seconds')} | {r.get('time_to_first_step')} | "
                     f"{r.get('step_seconds')} | {r.get('high_expert_s')} | {r.get('low_expert_s')} | "
                     f"{st.get('vae_decode')} | {r.get('peak_vram_alloc_gb')} | {pk.get('gpu_shared_gb')} | "
                     f"{pk.get('rss_gb')} | {(r.get('temporal') or {}).get('temporal_mad')} |")
    lines += ["", "## Baseline vs other engines (same case, rep 1)", "",
              "| Case | Engine | Speedup (total) | Latent cos | Latent PSNR dB | Video PSNR dB | Temporal MAD change % |",
              "|---|---|---:|---:|---:|---:|---:|"]
    base = {r["case"]: r for r in recs if r["engine"] == "baseline" and r["rep"] == 1 and r.get("stable")}
    for r in recs:
        b = base.get(r["case"])
        if not b or r["engine"] == "baseline" or r["rep"] != 1 or not r.get("stable"):
            continue
        row = {}
        try:
            row.update(latent_metrics(torch.load(b["latents"]), torch.load(r["latents"])))
        except Exception as error:
            row["latent_error"] = str(error)
        try:
            row.update(video_metrics(b["out"], r["out"]))
        except Exception as error:
            row["video_error"] = str(error)
        sp = (b.get("total_seconds") or 0) / r["total_seconds"] if r.get("total_seconds") else None
        lines.append(f"| {r['case']} | {r['engine']} | {sp and round(sp, 3)} | {row.get('latent_cos') and round(row['latent_cos'], 6)} | "
                     f"{row.get('latent_psnr_db') and round(row['latent_psnr_db'], 1)} | {row.get('video_psnr_db')} | "
                     f"{row.get('temporal_mad_change_pct')} |")
    text = "\n".join(lines) + "\n"
    (folder / "REPORT.md").write_text(text, encoding="utf-8")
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
    p.add_argument("--compare", default="", help="only rebuild REPORT.md of this bench folder")
    p.add_argument("--stop-on-failure", action="store_true")
    a, extra = p.parse_known_args()
    extra = [x for x in extra if x != "--"]
    if a.compare:
        print(compare(Path(a.compare)))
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
                        print(compare(folder))
                        return
    print(compare(folder))


if __name__ == "__main__":
    main()
