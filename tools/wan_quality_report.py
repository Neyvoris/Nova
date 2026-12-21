"""V19.5 visual diagnostics for bench folders. CPU only (RIFE test: --rife, short Vulkan use).

  python tools\\wan_quality_report.py DIR [DIR ..] [--reference LABEL] [--rife] [--out DIR]

Writes QUALITY.md, one contact sheet per run (same moments for every run) and compare-sheet.jpg. Per run, MEASURED:
  jump        biggest change between two GENERATED frames divided by the median change; a person or object that is
              replaced between two frames shows up here (also printed: at which output frame)
  drift       mean |frame - first frame| on a 1/8 scale copy, last quarter of the video (motion counts too)
  sharpness   Laplacian energy of the last quarter / first quarter (below 1: detail is getting lost)
  flicker     mean |x[t-1] - 2 x[t] + x[t+1]| on generated frames (motion counts too, compare same-motion runs)
  latent err  relative latent error against the reference per latent frame (only equal native frame counts)
  RIFE        predict every second generated frame from its neighbours and compare with the real one
These are proxies: there is no face-recognition model here. Always look at the contact sheets as well.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load_runs(folders) -> list[dict]:
    runs = []
    for folder in map(Path, folders):
        for line in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line) if line.strip() else {}
            if not r.get("stable") or not Path(r["out"]).is_file():
                continue
            meta = json.loads(Path(r["out"]).with_suffix(".json").read_text(encoding="utf-8"))
            native = meta.get("native_frames") or r["frames"]
            runs.append({**r, "native": native, "factor": max(1, (r["frames"] - 1) // max(1, native - 1)),
                         "fps": meta.get("fps") or 16, "folder": folder.name})
    return runs


def lap_energy(x):
    l = x[..., 1:-1, 1:-1] * 4 - x[..., :-2, 1:-1] - x[..., 2:, 1:-1] - x[..., 1:-1, :-2] - x[..., 1:-1, 2:]
    return float((l ** 2).mean())


def video_stats(video, factor: int) -> dict:
    """video uint8 [T,H,W,3]; only generated frames (every factor-th) are judged."""
    import numpy as np

    g = video[::factor].astype(np.float32)
    small = g[:, : g.shape[1] // 8 * 8, : g.shape[2] // 8 * 8]
    small = small.reshape(len(g), small.shape[1] // 8, 8, small.shape[2] // 8, 8, 3).mean((2, 4))
    d = np.abs(np.diff(small, axis=0)).mean((1, 2, 3))
    luma = g @ np.array([.299, .587, .114], np.float32)
    q = max(1, len(g) // 4)
    worst = int(d.argmax())
    return {"jump": round(float(d.max() / max(np.median(d), 1e-6)), 2),
            "jump_at": f"{worst * factor}-{(worst + 1) * factor}",
            "drift": round(float(np.abs(small[-q:] - small[0]).mean()), 2),
            "sharpness": round(lap_energy(luma[-q:]) / max(lap_energy(luma[:q]), 1e-6), 3),
            "flicker": round(float(np.abs(luma[:-2] - 2 * luma[1:-1] + luma[2:]).mean()), 3) if len(g) > 2 else None}


def latent_errors(ref: Path, path: Path):
    import torch

    a, b = (torch.load(p, map_location="cpu").float() for p in (ref, path))
    if a.shape != b.shape:
        return None
    dims = (0, 1, 3, 4)
    return [round(float(x), 3) for x in (a - b).square().sum(dims).sqrt() / a.square().sum(dims).sqrt()]


def rife_holdout(video, factor: int, pairs: int = 8) -> dict | None:
    """Interpolate generated frame i from i-1 and i+1: the error RIFE makes at TWICE this video's native spacing."""
    import subprocess
    import tempfile

    import numpy as np
    from PIL import Image
    import wan_bench
    import wan_interpolation

    exe, model = wan_interpolation.runtime()
    g = video[::factor]
    idx = np.unique(np.linspace(1, len(g) - 2, pairs).round().astype(int)) if len(g) > 2 else []
    psnr, ssim = [], []
    with tempfile.TemporaryDirectory() as t:
        p = [Path(t).resolve() / n for n in ("a.png", "b.png", "m.png")]
        for i in idx:
            Image.fromarray(g[i - 1]).save(p[0])
            Image.fromarray(g[i + 1]).save(p[1])
            subprocess.run([str(exe), "-m", model, "-0", str(p[0]), "-1", str(p[1]), "-o", str(p[2])],
                           cwd=exe.parent, check=True, timeout=180, capture_output=True)
            m = np.asarray(Image.open(p[2]).convert("RGB")).astype(np.float32)
            r = g[i].astype(np.float32)
            psnr.append(10 * np.log10(255 ** 2 / max(float(((m - r) ** 2).mean()), 1e-9)))
            ssim.append(wan_bench.ssim_frames(m[None], r[None]))
    return {"psnr": round(float(np.mean(psnr)), 1), "ssim": round(float(np.mean(ssim)), 3),
            "ssim_min": round(float(np.min(ssim)), 3)} if psnr else None


def sheet(video, title: str, n: int = 8, w: int = 240):
    import numpy as np
    from PIL import Image, ImageDraw

    idx = np.linspace(0, len(video) - 1, n).round().astype(int)
    h = round(video.shape[1] * w / video.shape[2])
    out = Image.new("RGB", (w * n, h + 20), "white")
    d = ImageDraw.Draw(out)
    d.text((4, 4), title, fill="black")
    for k, i in enumerate(idx):
        out.paste(Image.fromarray(video[i]).resize((w, h), Image.Resampling.LANCZOS), (k * w, 20))
        d.text((k * w + 4, 24), f"frame {i}", fill="yellow")
    return out


def main(argv=None) -> Path:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+")
    p.add_argument("--reference", default="")
    p.add_argument("--rife", action="store_true")
    p.add_argument("--out")
    a = p.parse_args(argv)
    import imageio.v3 as iio
    import numpy as np
    from PIL import Image

    out = Path(a.out or a.folders[0])
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(a.folders)
    if not runs:
        raise SystemExit("no finished runs in these folders")
    ref = next((r for r in runs if r["engine"] == a.reference), None) or \
        next((r for r in runs if r["engine"] in ("v19.5-ref", "v19.5-native", "v19.5-quality", "v19.4-restore",
                                                 "v19.4-control")), runs[0])
    lines = ["# Visual quality diagnostics (MEASURED proxies)", "", f"Reference: {ref['engine']} ({ref['folder']})", "",
             "| Run | Size | Native frames | Total s | Jump (at frame) | Drift | Sharpness end/start | Flicker | "
             "Latent error per latent frame | RIFE at 2x spacing: PSNR / SSIM / worst |",
             "|---|---|---:|---:|---|---:|---:|---:|---|---|"]
    sheets = []
    for r in runs:
        v = np.asarray(iio.imread(r["out"]))
        s = video_stats(v, r["factor"])
        same = (r["width"], r["height"], r["native"]) == (ref["width"], ref["height"], ref["native"])
        lat = latent_errors(Path(ref["latents"]), Path(r["latents"])) if r is not ref and same else None
        rf = rife_holdout(v, r["factor"]) if a.rife else None
        lines.append(f"| {r['engine']} | {r['width']}x{r['height']}x{r['frames']} | {r['native']} | "
                     f"{r.get('total_seconds')} | {s['jump']} ({s['jump_at']}) | {s['drift']} | {s['sharpness']} | "
                     f"{s['flicker']} | {'reference' if r is ref else lat or ''} | "
                     f"{'' if rf is None else '{psnr} / {ssim} / {ssim_min}'.format(**rf)} |")
        im = sheet(v, f"{r['engine']}  {r['native']} generated of {r['frames']} frames")
        prefix = r["folder"] + "-" if len(a.folders) > 1 else ""
        im.save(out / f"sheet-{prefix}{Path(r['out']).stem}.jpg", quality=88)
        sheets.append(im)
    big = Image.new("RGB", (max(i.width for i in sheets), sum(i.height for i in sheets)), "white")
    y = 0
    for im in sheets:
        big.paste(im, (0, y))
        y += im.height
    big.save(out / "compare-sheet.jpg", quality=88)
    text = "\n".join(lines) + "\n\n" + __doc__.split("Per run, MEASURED:\n")[1]
    (out / "QUALITY.md").write_text(text, encoding="utf-8")
    print(text)
    return out


if __name__ == "__main__":
    main()
