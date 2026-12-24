"""V19.5 second pass: does a size fit, and how long is a step? Real experts, real kernels, a few transformer blocks only.

  python tools\\wan_fit_probe.py [--width 960 --height 960] [--frames 129] [--blocks 8] [--profiles LIST]

Runs the first blocks of step 1 for every listed setup and stops. All 40 blocks of all 4 steps have the same shape, so
the VRAM peak is the peak of the whole denoising and 40 x the block time is one step. The VAE is not run (its input is
replaced by zeros), so VAE time, RIFE and expert loading are NOT in the numbers. Nothing is written to the history.
A setup is PROFILE or PROFILE:FACTOR (FACTOR 1 = generate every frame, 2 or 4 = RIFE makes the rest).
"""
import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


class ProbeDone(Exception):
    pass


def one(a) -> dict:
    import torch
    import wan_blocks
    import wan_memory
    import wan_video
    from diffusers import AutoencoderKLWan
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    from diffusers.models.modeling_outputs import AutoencoderKLOutput
    from PIL import Image

    def no_encode(self, x, *_, **__):
        b, _c, f, h, w = x.shape
        return AutoencoderKLOutput(latent_dist=DiagonalGaussianDistribution(
            torch.zeros(b, 32, (f - 1) // 4 + 1, h // 8, w // 8, device=x.device)))

    AutoencoderKLWan.encode = no_encode
    marks, plan = [], {}
    inner = wan_blocks.chunked_forward

    def timed(self, *args, **kw):
        torch.cuda.synchronize()
        marks.append(time.perf_counter())
        if len(marks) > a.blocks:
            raise ProbeDone
        plan["chunk"] = self._nova_cfg.chunk
        plan["fallbacks"] = dict(getattr(self._nova_cfg.attention, "stats", {}).get("reasons") or {})
        return inner(self, *args, **kw)

    wan_blocks.chunked_forward = timed
    profile, _, factor = a.one.partition(":")
    error = None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        image = Path(tmp) / "grey.png"
        Image.new("RGB", (a.width, a.height), (128, 128, 128)).save(image)
        flags = ["--image", str(image), "--prompt", "probe", "--width", str(a.width), "--height", str(a.height),
                 "--frames", str(a.frames), "--speed-profile", profile, "--out", str(Path(tmp) / "probe.mp4"),
                 "--history", "off", "--cond-cache", "off", "--live", "off"]
        if factor:
            flags += ["--interpolate", factor]
        args = wan_video.parse(flags)
        shared = None
        device = torch.device("cuda")

        def shared_now():
            return wan_memory.MemoryManager(device, None, log=lambda *_: None).gpu().get("own_shared_gb")

        try:
            wan_video.generate(args)
        except ProbeDone:
            shared = shared_now()
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:200]}"
    d = [y - x for x, y in zip(marks, marks[1:])]
    block = statistics.median(d[2:]) if len(d) > 3 else None
    return {"setup": a.one, "size": f"{a.width}x{a.height}", "generated": (a.frames - 1) // args.interpolate + 1,
            "output": a.frames, "chunk": plan.get("chunk"), "fallbacks": plan.get("fallbacks"), "peak_alloc_gb": PEAK.get("alloc"),
            "peak_reserved_gb": PEAK.get("reserved"), "shared_gb": shared, "block_s": block and round(block, 2),
            "step_s": block and round(40 * block, 1), "blocks": [round(x, 2) for x in d], "error": error}


PEAK: dict = {}


def _keep_peak():
    """generate() resets and frees everything on the way out, so remember the peak while it runs."""
    import torch
    import wan_video

    inner = wan_video._cleanup_gpu

    def cleanup(*a, **k):
        PEAK.update(alloc=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    reserved=round(torch.cuda.max_memory_reserved() / 2**30, 2))
        return inner(*a, **k)

    wan_video._cleanup_gpu = cleanup


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=960)
    p.add_argument("--frames", type=int, default=129)
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--profiles", default="v19.5-quality,v19.5-balanced,v19.5-quality:1")
    p.add_argument("--one", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.one:
        _keep_peak()
        print("PROBE " + json.dumps(one(a)), flush=True)
        return 0
    print(f"{'setup':20} {'generated':>9} {'peak GiB':>9} {'reserved':>9} {'shared':>7} {'s/block':>8} "
          f"{'s/step':>7}  4 steps")
    for setup in a.profiles.split(","):          # one process each: no leftovers from the setup before
        run = subprocess.run([sys.executable, __file__, "--one", setup, *(
            x for k in ("width", "height", "frames", "blocks") for x in ("--" + k, str(getattr(a, k))))],
            capture_output=True, text=True, encoding="utf-8", errors="replace")
        line = next((x[6:] for x in run.stdout.splitlines() if x.startswith("PROBE ")), None)
        r = json.loads(line) if line else {"error": (run.stdout + run.stderr)[-400:]}
        if r.get("block_s") is None:
            print(f"{setup:20} does not run: {r.get('error')}")
            continue
        print(f"{setup:20} {r['generated']:>9} {r['peak_alloc_gb']:>9} {r['peak_reserved_gb']:>9} "
              f"{r['shared_gb'] if r['shared_gb'] is not None else '?':>7} {r['block_s']:>8} {r['step_s']:>7}  "
              f"{4 * r['step_s'] / 60:.0f} min   blocks {r['blocks']}"
              + (f"   attention fallbacks {r['fallbacks']}" if r.get("fallbacks") else ""), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
