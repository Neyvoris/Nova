"""Stand-in worker for model-free tests: same protocol, no torch, no models.

job["mock"] options: steps, step_time, load_time, fail ("error" | "oom" | "crash" | "hang"),
fail_at (step), noise (print non-protocol lines).
"""
import struct
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import emit, serve  # noqa: E402


def tiny_png(path: Path, w=8, h=8):
    raw = b"".join(b"\x00" + bytes([200, 80, 40]) * w for _ in range(h))

    def chunk(kind, data):
        c = struct.pack(">I", len(data)) + kind + data
        return c + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def run_job(job, api):
    _cancelled, _check, stage, progress = api
    m = job.get("mock") or {}
    steps, dt = int(m.get("steps", 4)), float(m.get("step_time", 0.02))
    if m.get("noise"):
        print("Loading pipeline components...: 100%|##########| 5/5 (mock noise)", flush=True)
    stage("load", "mock model")
    time.sleep(float(m.get("load_time", 0.02)))
    stage("denoise", f"{steps} steps")
    for i in range(steps):
        once = m.get("fail_once_file")
        if once and int(m.get("fail_at", 1)) == i and Path(once).exists():
            Path(once).unlink()
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB (mock, once)")
        if m.get("fail") and int(m.get("fail_at", 1)) == i:
            if m["fail"] == "crash":
                sys.stdout.flush()
                import os
                os._exit(7)
            if m["fail"] == "hang":
                while True:
                    time.sleep(1)
            if m["fail"] == "oom":
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB (mock)")
            raise ValueError("mock failure")
        time.sleep(dt)
        progress(i + 1, steps, "denoise")
    stage("save", "")
    out = Path(job["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".png":
        tiny_png(out)
    else:
        out.write_bytes(b"\x00\x00\x00\x18ftypmp42mock-video")
    return [str(out)], {"mock": True, "kind": job.get("kind")}


if __name__ == "__main__":
    serve(run_job)
