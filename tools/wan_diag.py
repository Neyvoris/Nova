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
"""Round V10: model-free diagnostics for the Nova video engine.

Loads no model. Checks library versions, checkpoint files (sizes and headers only), GPU state
(nvidia-smi, free VRAM, PCIe link, shared memory of running video workers), attention kernels
(tiny 64-token tensors), the VRAM plan of the six benchmark sizes, the multimodal controller
state (queue, last video job, heartbeat), and the Windows System log for GPU driver resets
and unexpected shutdowns in the last N days.

  python tools\\wan_diag.py [--days 7] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

NOVA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NOVA / "tools"))
sys.path.insert(0, str(NOVA / "multimodal"))

OK, WARN = "[ok]  ", "[!!]  "


def say(good, name, detail=""):
    print(f"  {OK if good else WARN}{name:<34} {detail}")


def versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for mod in ("torch", "diffusers", "transformers", "accelerate", "peft", "comfy_kitchen", "safetensors",
                "triton", "flash_attn", "xformers", "sageattention"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "installed")
        except Exception:
            out[mod] = None
    try:
        import torch

        out["cuda"] = torch.version.cuda
        out["cudnn"] = torch.backends.cudnn.version()
        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
            out["sm"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
    except Exception:
        pass
    return out


def checkpoints() -> dict:
    import wan_video as wv

    res = {}
    for p in (wv.HIGH, wv.LOW, wv.LORA_HIGH, wv.LORA_LOW):
        size, _ = wv.EXPECTED[p.name]
        res[p.name] = "missing" if not p.is_file() else ("ok" if p.stat().st_size == size else "size mismatch")
    for name in ("vae/diffusion_pytorch_model.safetensors", "text_encoder/config.json", "tokenizer/tokenizer.json"):
        res[name] = "ok" if (wv.SUPPORT / name).is_file() else "missing"
    return res


def controller_state() -> dict:
    jobs_p = NOVA / "outputs" / "multimodal" / "jobs.json"
    out = {}
    try:
        jobs = json.loads(jobs_p.read_text(encoding="utf-8"))
        jobs = jobs.get("jobs", jobs) if isinstance(jobs, dict) else jobs
        vids = [j for j in (jobs.values() if isinstance(jobs, dict) else jobs) if j.get("kind") == "video"]
        vids.sort(key=lambda j: j.get("created", 0))
        if vids:
            j = vids[-1]
            out["last_video_job"] = {k: j.get(k) for k in ("id", "status", "width", "height", "frames", "attempts",
                                                          "error", "failure_reason", "source")}
        out["queued_video"] = sum(1 for j in vids if j.get("status") in ("queued", "running"))
    except Exception as error:
        out["jobs_error"] = str(error)
    try:
        import video_guard

        hbs = sorted((NOVA / "outputs" / "multimodal").rglob("*.heartbeat.json"), key=lambda p: p.stat().st_mtime)
        if hbs:
            hb = video_guard.read_heartbeat(hbs[-1])
            out["last_heartbeat"] = {"file": str(hbs[-1]), "age_s": hb.get("_age_s") if hb else None,
                                     "stage": (hb or {}).get("stage"), "stalled": (hb or {}).get("stalled")}
    except Exception as error:
        out["heartbeat_error"] = str(error)
    out["stop_file"] = (NOVA / "outputs" / "multimodal" / "STOP").exists()
    return out


def system_events(days: int) -> dict:
    import video_guard

    since = time.time() - days * 86400
    ev = video_guard.gpu_events_since(since)
    by = {}
    for e in ev:
        key = f"{e.get('provider', '?')} {e.get('id', '?')}"
        by[key] = by.get(key, 0) + 1
    return {"days": days, "gpu_events": len(ev), "by_kind": by, "last": ev[-3:],
            "boot_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(video_guard.boot_time() or 0))}


def main():
    import warnings

    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--json", default="")
    a = p.parse_args()
    report = {"time": time.strftime("%Y-%m-%d %H:%M:%S")}
    print("Nova video diagnostics (no model is loaded)\n")

    print("Libraries")
    v = report["versions"] = versions()
    say(bool(v.get("torch")), "torch", f"{v.get('torch')} CUDA {v.get('cuda')} cuDNN {v.get('cudnn')}")
    say(bool(v.get("diffusers")), "diffusers", str(v.get("diffusers")))
    say(bool(v.get("comfy_kitchen")), "comfy_kitchen (FP8 loader)", str(v.get("comfy_kitchen")))
    say(True, "optional kernels", ", ".join(f"{k}={'yes' if v.get(k) else 'no'}"
                                             for k in ("triton", "flash_attn", "xformers", "sageattention")))
    say(bool(v.get("gpu")), "GPU", f"{v.get('gpu')} SM {v.get('sm')}")

    print("\nCheckpoints (size only, nothing opened)")
    c = report["checkpoints"] = checkpoints()
    for k, s in c.items():
        say(s == "ok", k, s)

    print("\nGPU now")
    import wan_telemetry as wt

    smi = report["nvidia_smi"] = wt.nvidia_smi()
    say(bool(smi), "nvidia-smi", json.dumps(smi)[:160])
    try:
        import torch

        free, total = torch.cuda.mem_get_info()
        report["vram_free_gb"] = round(free / 2 ** 30, 2)
        say(free > 6.0 * 2 ** 30, "free VRAM", f"{free / 2 ** 30:.2f} of {total / 2 ** 30:.2f} GiB "
            "(desktop apps use the rest; the engine budget is min(7.0, free - 0.5))")
    except Exception as error:
        say(False, "free VRAM", str(error))

    print("\nAttention kernels (64-token test tensors)")
    import wan_attention

    pr = report["attention"] = wan_attention.probe()
    for k, val in pr.items():
        say(val is not False or k in ("flash", "flash_compiled"), k, str(val))

    print("\nVRAM plan of the benchmark sizes (ESTIMATE, budget 6.0 GiB)")
    import wan_bench
    import wan_vram

    report["plans"] = {}
    for case, (w, h, f) in wan_bench.CASES.items():
        pl = wan_vram.plan(w, h, f, budget_gb=6.0)
        report["plans"][case] = {"tokens": pl.tokens, "chunk": pl.chunk, "est_peak_gb": pl.est_peak_gb,
                                 "stock_peak_gb": pl.baseline_peak_gb, "fits": pl.fits}
        say(pl.fits, f"{w}x{h}x{f}", f"optimized {pl.est_peak_gb} GiB, stock {pl.baseline_peak_gb} GiB, chunk {pl.chunk}")

    print("\nController")
    cs = report["controller"] = controller_state()
    lj = cs.get("last_video_job") or {}
    say(lj.get("status") != "running" or bool(cs.get("last_heartbeat")), "last video job",
        f"{lj.get('id')} {lj.get('status')} {lj.get('width')}x{lj.get('height')}x{lj.get('frames')} "
        f"attempts {lj.get('attempts')} {lj.get('failure_reason') or ''}")
    say(not cs.get("stop_file"), "STOP file", "present" if cs.get("stop_file") else "absent")
    if cs.get("last_heartbeat"):
        hb = cs["last_heartbeat"]
        say(not hb.get("stalled"), "last heartbeat", f"{hb.get('stage')} age {hb.get('age_s')} s")

    print(f"\nWindows System log, last {a.days} days (read-only)")
    try:
        se = report["events"] = system_events(a.days)
        say(se["gpu_events"] == 0, "GPU driver events", f"{se['gpu_events']}{'+ (query capped at 50)' if se['gpu_events'] >= 50 else ''} {se['by_kind']}")
        say(True, "last boot", se["boot_time"])
    except Exception as error:
        say(False, "event log", str(error))

    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
        print(f"\nSaved {a.json}")
    print("\nDone. Nothing was loaded onto the GPU except the tiny attention test tensors.")


if __name__ == "__main__":
    main()
