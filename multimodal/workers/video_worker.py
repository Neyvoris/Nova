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
"""Wan 2.2 I2V A14B Uncensored worker: runs tools\\wan_video.py (selected rzgar
checkpoints only) with stage/step progress and cancellation between steps.
One job per process lifetime is typical; the controller ends the worker after
each video so every byte of the 14.5 GB experts is returned to Windows.

Round V1-V10: engine options come from the controller config ("video" section, key
"engine_args": a list of extra wan_video.py flags, e.g. ["--engine", "baseline"]); the worker
writes <out>.heartbeat.json / .perf.jsonl / .perf.md next to the video (wan_telemetry.py) and
checks for cancellation between transformer blocks, not only between steps.
diffusers is pinned to the commit the last runs used (3a37ebf) so uv stops re-resolving the
git HEAD (and rebuilding diffusers) on every worker start."""
import os
import sys
import time
from pathlib import Path

T_IMPORT = time.time()

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tools"))
from protocol import emit, serve  # noqa: E402


def run_job(job, api):
    import wan_video as wv

    cancelled, _check, stage, progress = api
    argv = ["--image", job["image"], "--prompt", job["prompt"], "--width", str(job["width"]),
            "--height", str(job["height"]), "--frames", str(job.get("frames", 81)), "--fps", str(job.get("fps", 16)),
            "--seed", str(job.get("seed", 42)), "--out", job["out"],
            "--blocks-per-group", str(job.get("blocks_per_group", 1))]
    if job.get("negative"):
        argv += ["--negative", job["negative"]]
    if not job.get("lightx2v", True):
        argv += ["--no-lightx2v"]
    if job.get("steps"):
        argv += ["--steps", str(job["steps"])]
    if job.get("fp8_matmul") and job.get("speed_profile") not in ("v19.4-restore","v19.4-control","v19.5-quality","v19.5-balanced"):
        argv += ["--fp8-matmul"]
    if job.get("speed_profile"):                       # Round V11 (quality | balanced | turbo-fp8 | auto)
        argv += ["--speed-profile", str(job["speed_profile"])]
    if job.get("quality_pref"):
        argv += ["--quality-pref", str(job["quality_pref"])]
    argv += [str(x) for x in (job.get("engine_args") or [])]
    args = wv.parse(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        import psutil

        startup = T_IMPORT - psutil.Process().create_time()
    except Exception:
        startup = None
    out = wv.generate(args, hooks={"stage": lambda n, d="": stage(n, d),
                                   "progress": lambda s, n: progress(s, n, "denoise"),
                                   "cancelled": cancelled, "job": job["id"]})
    emit("preview", job=job["id"], path=job["image"])
    import json

    meta = json.loads(Path(out).with_suffix(".json").read_text(encoding="utf-8"))
    meta["model"] = "rzgar/wan2.2-i2v-A14B-Uncensored-base (High_R1 + Low_R1)"
    meta["worker_python_startup_s"] = round(startup, 1) if startup is not None else None
    return [str(out)], meta


if __name__ == "__main__":
    serve(run_job)
