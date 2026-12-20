"""Round V16.1: Nova video progress DEMO (no model, no GPU work, ~18 s).

Plays two short simulated video jobs through the REAL telemetry (wan_telemetry.Telemetry: state machine,
stage stack, ETA model, heartbeat files) and the REAL CMD dashboard (wan_console), so the live view in this
console and the Video generation section of Nova Monitor can be checked without loading Wan.

Everything it writes is marked demo=true and goes to outputs\\wan\\demo\\ (heartbeats, perf.jsonl); it never
writes perf-history.jsonl, bench folders or results. The numbers it shows (step times, VAE calls) are
SIMULATED. The GPU/RAM fields are real readings of this PC (read-only probes; nothing runs on the GPU).

  python tools\\wan_demo.py            two simulated runs (about 18 s)
  python tools\\wan_demo.py --fail     the second run fails during the low-noise expert (error display)
  python tools\\wan_demo.py --speed 2  twice as fast
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
NOVA = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import wan_console  # noqa: E402
import wan_live  # noqa: E402
import wan_telemetry  # noqa: E402

DEMO_DIR = NOVA / "outputs" / "wan" / "demo"
# simulated seconds per stage at --speed 1 (two runs ~ 18 s)
SIM = {"init": 0.5, "t5_load": 0.45, "t5_encode": 0.3, "vae_load": 0.35, "load_high": 0.75, "enc_call": 0.05,
       "block": 0.0115, "swap": 0.3, "load_low": 0.6, "dec_call": 0.12, "mp4": 0.5, "save": 0.2}
ENC_CALLS, DEC_CALLS, BLOCKS, STEPS, SWITCH = 26, 13, 40, 4, 2


class DemoFailure(RuntimeError):
    pass


def simulate(tel, k: float, cache_hit: bool, fail_at_step: int | None = None, cancelled=lambda: False) -> None:
    def nap(sec):
        end = time.time() + sec * k
        while time.time() < end:
            if cancelled():
                raise KeyboardInterrupt
            time.sleep(min(0.05, max(end - time.time(), 0)))

    tel.set_priors({"VAE_ENCODING": ENC_CALLS * SIM["enc_call"] * k, "VAE_DECODING": DEC_CALLS * SIM["dec_call"] * k,
                    "step_high": BLOCKS * SIM["block"] * k, "step_low": BLOCKS * SIM["block"] * k,
                    "LOADING_HIGH_EXPERT": SIM["load_high"] * k, "LOADING_LOW_EXPERT": SIM["load_low"] * k,
                    "SWITCHING_EXPERTS": SIM["swap"] * k, "VIDEO_ENCODING": SIM["mp4"] * k, "SAVING": SIM["save"] * k,
                    "LOADING_VAE": SIM["vae_load"] * k, "ENCODING_PROMPT": SIM["t5_encode"] * k},
                   STEPS, SWITCH, basis="DEMO priors (simulated)", spread=0.1)
    nap(SIM["init"])
    with tel.stage("image_preprocess", gpu=False):
        nap(0.05)
    tel.progress(stage="text_encoder", detail="umT5-XXL (simulated)")
    with tel.stage("text_encoder", gpu=False):
        if cache_hit:
            tel.set_lifecycle("ENCODING_PROMPT", "prompt embedding cache hit (simulated)")
            nap(0.1)
        else:
            nap(SIM["t5_load"])
            tel.mark("t5_load", SIM["t5_load"] * k)
            nap(SIM["t5_encode"])
    tel.progress(stage="vae_load", detail="Wan 2.1 VAE (simulated)")
    with tel.stage("vae_load", gpu=False):
        nap(SIM["vae_load"])
    tel.progress(stage="load_high", detail="high-noise expert (simulated)")
    with tel.stage("load_high", gpu=False):
        nap(SIM["load_high"])
    tel.progress(stage="denoise", detail="high-noise expert")
    with tel.stage("denoise_total", gpu=False):
        with tel.stage("vae_encode", gpu=False):
            tel.vae_progress("encode", 0, ENC_CALLS, None, tile=1, tiles=2, chunk=0, chunks=13)
            for i in range(1, ENC_CALLS + 1):
                nap(SIM["enc_call"])
                tile = (i - 1) // 13 + 1
                tel.vae_progress("encode", i, ENC_CALLS, None, tile=tile, tiles=2, chunk=i - (tile - 1) * 13, chunks=13)
        for step in range(1, STEPS + 1):
            expert = "high" if step <= SWITCH else "low"
            tel.step_begin(step, STEPS, expert)
            for b in range(BLOCKS):
                tel.block_begin(b, BLOCKS)
                for part in ("self_attn", "cross_attn", "ffn"):
                    tel.block_part(part, "begin")
                    nap(SIM["block"] / 3)
                    tel.block_part(part, "end")
                tel.block_end(b)
                if fail_at_step == step and b == 17:
                    raise DemoFailure("simulated CUDA out of memory in block 18 (DEMO: nothing ran on the GPU)")
            tel.step_end()
            if step == SWITCH:
                tel.progress(stage="load_low", detail="low-noise expert (simulated)")
                with tel.stage("swap_experts", gpu=False):
                    nap(SIM["swap"])
                    with tel.stage("load_low", gpu=False):
                        nap(SIM["load_low"])
                tel.progress(stage="denoise", detail="low-noise expert")
    with tel.stage("free_experts", gpu=False):
        nap(0.1)
    tel.progress(stage="decode", detail="Wan 2.1 VAE, tiled (simulated)")
    with tel.stage("vae_decode", gpu=False):
        tel.vae_progress("decode", 0, DEC_CALLS, None, tile=1, tiles=1, chunk=0, chunks=13)
        for i in range(1, DEC_CALLS + 1):
            nap(SIM["dec_call"])
            tel.vae_progress("decode", i, DEC_CALLS, None, tile=1, tiles=1, chunk=i, chunks=13)
    tel.progress(stage="encode_mp4", detail="x264 (simulated, no file written)")
    with tel.stage("mp4_encode", gpu=False):
        nap(SIM["mp4"])
    with tel.stage("saving", gpu=False):
        nap(SIM["save"])


class DemoSuite:
    def __init__(self, total: int):
        self.total, self.index, self.label = total, 0, ""
        self.started = time.time()
        self.path = wan_live.live_dir() / f"suite-{os.getpid()}.json"
        self.per_run = None
        self.done = []

    def as_dict(self, hb=None) -> dict:
        cur = (hb or {}).get("eta_s")
        eta = None
        if cur is not None and self.per_run:
            eta = cur + self.per_run * (self.total - self.index)
        return {"schema": wan_live.SCHEMA, "type": "suite", "pid": os.getpid(), "pid_created": wan_live.process_created(),
                "demo": True, "folder": "demo", "total": self.total, "index": self.index, "label": self.label,
                "started_at": round(self.started, 1), "heartbeat_at": round(time.time(), 2),
                "eta_s": eta and round(eta, 1), "finish_at": eta and round(time.time() + eta, 1), "state": "running",
                "done": self.done}

    def write(self, hb=None):
        wan_live.write_json(self.path, self.as_dict(hb))

    def close(self):
        try:
            d = self.as_dict()
            d["state"] = "finished"
            wan_live.write_json(self.path.with_name("last-suite.json"), d)
            self.path.unlink()
        except OSError:
            pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--fail", action="store_true", help="make the last run fail (shows the error display)")
    a = ap.parse_args(argv)
    k = 1.0 / max(a.speed, 0.05)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    suite = DemoSuite(a.runs)
    holder = {"tel": None}

    def source():
        tel = holder["tel"]
        hb = tel.last_hb if tel is not None else None
        return hb, suite.as_dict(hb), {"demo": True, "profile": "DEMO", "width": 832, "height": 480, "frames": 49,
                                       "fps": 16, "steps": 4}

    con = wan_console.LiveConsole(source, interval=0.25).start()
    say = (con.print_above if con.mode != "off" else print)
    say("NOVA VIDEO PROGRESS DEMO: simulated jobs, no model is loaded and nothing runs on the GPU.")
    say(f"Nova Monitor shows the same jobs (Video generation section) while this runs. Files: {DEMO_DIR}")
    t0 = time.time()
    rc = 0
    try:
        for i in range(1, a.runs + 1):
            suite.index, suite.label = i, f"demo run {i}"
            name = f"demo-{time.strftime('%Y%m%d-%H%M%S')}-r{i}"
            run_info = {"model": "DEMO - Wan 2.2 I2V A14B (not loaded)", "profile_label": "DEMO (simulated)",
                        "width": 832, "height": 480, "frames": 49, "fps": 16, "steps": STEPS,
                        "bench_id": "demo", "bench_index": i, "bench_total": a.runs, "bench_label": f"demo run {i}"}
            tel = wan_telemetry.Telemetry(DEMO_DIR / name, level="light", heartbeat_s=30.0, job=name, live=True,
                                          live_s=0.25, run_info=run_info, demo=True, log=lambda m: None)
            holder["tel"] = tel
            tel.start_heartbeat()
            r0 = time.time()
            fail_step = 3 if (a.fail and i == a.runs) else None
            try:
                simulate(tel, k, cache_hit=i > 1, fail_at_step=fail_step)
                tel.finish(True, result={"demo": True})
                dt = time.time() - r0
                suite.per_run = suite.per_run or dt
                suite.done.append({"name": name, "ok": True, "total_s": round(dt, 1)})
                say(wan_console.colorize(f"[DONE] demo run {i}/{a.runs}: {dt:.1f} s (SIMULATED)", "green", con.color))
            except DemoFailure as error:
                tel.finish(False, error=str(error))
                suite.done.append({"name": name, "ok": False})
                say(wan_console.colorize(f"[FAIL] demo run {i}/{a.runs}: {error}", "red", con.color))
                rc = 1
            except KeyboardInterrupt:
                tel.finish(False, error="Cancelled by the user", cancelled=True)
                raise
            suite.write()
            time.sleep(0.6)            # let the finished frame be seen
    except KeyboardInterrupt:
        rc = 130
        say(wan_console.colorize("Demo cancelled (Ctrl+C): the job is shown as CANCELLED", "yellow", con.color))
    finally:
        con.stop(final_draw=True)
        suite.close()
    lines = ["DEMO COMPLETED" if rc == 0 else ("DEMO CANCELLED" if rc == 130 else "DEMO COMPLETED WITH A SIMULATED ERROR"),
             f"Runs: {a.runs}    Total time: {wan_live.fmt_hms(time.time() - t0)}",
             "All numbers above were SIMULATED; nothing was written to benchmark results or history.",
             f"Demo files: {DEMO_DIR}"]
    if con.mode == "fancy":
        print("\n".join(wan_console.box(lines, unicode=con.unicode, color=con.color,
                                        style="green" if rc == 0 else "yellow")))
    else:
        print("\n".join(lines))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
