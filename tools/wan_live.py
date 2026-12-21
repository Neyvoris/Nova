"""Round V16: one live-telemetry source for the Wan video engine (CMD dashboard + Nova Monitor).

Stdlib only: imported by the engine (wan_telemetry / wan_video), the benchmark parent (wan_bench),
the progress demo (wan_demo), the multimodal controller and the Nova Monitor server (system Python).

Files (all JSON, written atomically: temp file + os.replace, retried while a reader holds the target):
  <job>.heartbeat.json            next to the video (existing V1 contract, read by video_guard)
  outputs/wan/live/wan-<pid>.json  live mirror of the running job's heartbeat (found without knowing paths)
  outputs/wan/live/suite-<pid>.json benchmark suite state written by the bench parent / demo
  outputs/wan/live/last.json       snapshot of the last job that reached a terminal state

Readers never trust a file by its existence: a job is ACTIVE only while its process is alive and is the
same process (pid + creation time, so a reused PID never revives an old heartbeat), and the state is not
terminal. Dead processes with a non-terminal heartbeat are reported as INTERRUPTED, never as running.

The lifecycle (V16.1) follows the real order of wan_video._generate:
  INITIALIZING -> (LOADING_TEXT_ENCODER) -> ENCODING_PROMPT -> LOADING_VAE -> LOADING_HIGH_EXPERT ->
  VAE_ENCODING -> DENOISING_HIGH -> SWITCHING_EXPERTS -> LOADING_LOW_EXPERT -> DENOISING_LOW ->
  VAE_DECODING -> VIDEO_ENCODING -> SAVING -> FINISHED | FAILED | CANCELLED
The pipeline encodes the conditioning video INSIDE the diffusers call, i.e. after the high expert is
loaded and before step 1; that is why VAE_ENCODING comes after LOADING_HIGH_EXPERT.

ETA (V16.2): EtaModel sums per-stage expected costs (priors from measured history at the same size, or
scaled from the nearest size) and replaces each stage's prior with live measurements as soon as they exist
(VAE calls per tile/chunk, transformer block times, finished steps). Robust rates (median window with outlier
clipping and regime-shift detection) keep a single slow sample from swinging the estimate; a slow VAE encode
re-scales the decode prior (same memory state). With no usable data it returns None ("Estimating...").
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from collections import deque
from pathlib import Path

SCHEMA = "nova.wan.live/2"
NOVA = Path(__file__).resolve().parents[1]

STATES = [
    ("INITIALIZING", "Model initialization"),
    ("LOADING_TEXT_ENCODER", "Loading text encoder"),
    ("ENCODING_PROMPT", "Text encoder"),
    ("LOADING_VAE", "Loading VAE"),
    ("LOADING_HIGH_EXPERT", "Loading high-noise expert"),
    ("VAE_ENCODING", "VAE encoding"),
    ("DENOISING_HIGH", "High-noise expert"),
    ("SWITCHING_EXPERTS", "Switching experts"),
    ("LOADING_LOW_EXPERT", "Loading low-noise expert"),
    ("DENOISING_LOW", "Low-noise expert"),
    ("VAE_DECODING", "VAE decoding"),
    ("VIDEO_ENCODING", "MP4 encoding"),
    ("SAVING", "Saving and verifying"),
    ("FINISHED", "Finished"),
    ("FAILED", "Failed"),
    ("CANCELLED", "Cancelled"),
]
ORDER = [s for s, _ in STATES]
LABELS = dict(STATES)
INDEX = {s: i for i, s in enumerate(ORDER)}
TERMINAL = {"FINISHED", "FAILED", "CANCELLED"}
PIPELINE = ORDER[:INDEX["SAVING"] + 1]

# Rows shown to the user (CMD + Monitor): label, member states.
GROUPS = [
    ("Model initialization", ("INITIALIZING",)),
    ("Text encoder", ("LOADING_TEXT_ENCODER", "ENCODING_PROMPT")),
    ("Loading models", ("LOADING_VAE", "LOADING_HIGH_EXPERT")),
    ("VAE encoding", ("VAE_ENCODING",)),
    ("High noise expert", ("DENOISING_HIGH",)),
    ("Expert switch", ("SWITCHING_EXPERTS", "LOADING_LOW_EXPERT")),
    ("Low noise expert", ("DENOISING_LOW",)),
    ("VAE decoding", ("VAE_DECODING",)),
    ("MP4 encoding", ("VIDEO_ENCODING", "SAVING")),
]

# Telemetry stage name -> lifecycle state. None = transparent (the parent stage stays current).
_STAGE_MAP = {
    "init": "INITIALIZING", "image_preprocess": "INITIALIZING", "startup": "INITIALIZING",
    "text_encoder_load": "LOADING_TEXT_ENCODER", "text_encoder": "LOADING_TEXT_ENCODER",
    "vae_load": "LOADING_VAE", "load_high": "LOADING_HIGH_EXPERT",
    "image_to_tensor": None, "vae_encode": "VAE_ENCODING",
    "swap_experts": "SWITCHING_EXPERTS", "load_low": "LOADING_LOW_EXPERT",
    "free_experts": "VAE_DECODING", "decode": "VAE_DECODING", "vae_decode": "VAE_DECODING",
    "interpolate": "VIDEO_ENCODING",
    "encode_mp4": "VIDEO_ENCODING", "mp4_encode": "VIDEO_ENCODING", "saving": "SAVING",
    "finished": "FINISHED", "failed": "FAILED", "cancelled": "CANCELLED",
}


def canonical(stage: str | None, expert: str | None = None, step_started: bool = False) -> str | None:
    """Lifecycle state for a raw telemetry stage name (None: transparent / unknown)."""
    if not stage:
        return None
    if stage in ("denoise", "denoise_total", "step"):
        if not step_started:
            return "VAE_ENCODING"          # the diffusers call encodes the conditioning video before step 1
        return "DENOISING_LOW" if expert == "low" else "DENOISING_HIGH"
    if stage in INDEX:
        return stage
    return _STAGE_MAP.get(stage)


def stage_rows(hb: dict | None, now: float | None = None) -> list[dict]:
    """The 9 display rows (CMD dashboard and Nova Monitor share this): status DONE|RUN|WAIT|FAIL|STOP,
    label, seconds (spent; for RUN including the time in the current state)."""
    now = now or time.time()
    hb = hb or {}
    life = hb.get("lifecycle") or "INITIALIZING"
    done = hb.get("stages_done") or {}
    since = hb.get("lifecycle_since") or now
    failed_in = hb.get("failed_in")
    cur = INDEX.get(failed_in if life in ("FAILED", "CANCELLED") and failed_in else life, 0)
    rows = []
    for label, members in GROUPS:
        lo = min(INDEX[m] for m in members)
        hi = max(INDEX[m] for m in members)
        spent = sum(float(done.get(m) or 0) for m in members)
        if life == "FINISHED" or cur > hi:
            rows.append({"status": "DONE", "label": label, "s": round(spent, 1) if spent else None})
        elif life in ("FAILED", "CANCELLED"):
            if lo <= cur <= hi:
                rows.append({"status": "FAIL" if life == "FAILED" else "STOP", "label": label, "s": round(spent, 1)})
            else:
                rows.append({"status": "WAIT", "label": label, "s": None})
        elif lo <= cur <= hi:
            rows.append({"status": "RUN", "label": label, "s": round(spent + max(now - float(since), 0), 1)})
        else:
            rows.append({"status": "WAIT", "label": label, "s": None})
    return rows


def group_of(state: str) -> int | None:
    for i, (_, members) in enumerate(GROUPS):
        if state in members:
            return i
    return None


# ------------------------------------------------------------------ files
def live_dir() -> Path:
    return Path(os.environ.get("NOVA_WAN_LIVE_DIR") or (NOVA / "outputs" / "wan" / "live"))


def write_json(path: Path, obj: dict, retries: int = 6) -> bool:
    """Atomic replace. On Windows os.replace fails while a reader has the target open: retry briefly,
    then give up (the next tick writes again). Never raises."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(obj, ensure_ascii=False, default=str)
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(data)
    except OSError:
        return False
    for i in range(retries):
        try:
            os.replace(tmp, path)
            return True
        except PermissionError:
            time.sleep(0.01 * (i + 1))
        except OSError:
            break
    try:
        tmp.unlink()
    except OSError:
        pass
    return False


_LAST_GOOD: dict[str, tuple[float, dict]] = {}


def read_json(path: Path) -> dict | None:
    """Tolerates partially written / locked files: one quick retry, then the last good copy (if the file
    did not change since), else None."""
    path = Path(path)
    for attempt in range(2):
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            obj = json.loads(text)
            if isinstance(obj, dict):
                try:
                    _LAST_GOOD[str(path)] = (path.stat().st_mtime, obj)
                except OSError:
                    pass
                return obj
        except FileNotFoundError:
            _LAST_GOOD.pop(str(path), None)
            return None
        except (OSError, ValueError):
            time.sleep(0.03)
    cached = _LAST_GOOD.get(str(path))
    return dict(cached[1]) if cached else None


# ------------------------------------------------------------------ processes
def process_created(pid: int | None = None) -> float | None:
    """Unix creation time of a process (Windows GetProcessTimes; /proc elsewhere). None if unknown/dead."""
    pid = int(pid or os.getpid())
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.windll.kernel32
            k32.OpenProcess.restype = wintypes.HANDLE
            h = k32.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return None
            try:
                code = wintypes.DWORD()
                if k32.GetExitCodeProcess(h, ctypes.byref(code)) and code.value != 259:   # STILL_ACTIVE
                    return None
                c, e, k, u = (wintypes.FILETIME() for _ in range(4))
                if not k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u)):
                    return None
                ft = (c.dwHighDateTime << 32) | c.dwLowDateTime
                return ft / 1e7 - 11644473600.0
            finally:
                k32.CloseHandle(h)
        except Exception:
            return None
    try:
        os.kill(pid, 0)
    except OSError:
        return None
    try:
        with open(f"/proc/{pid}/stat") as f:
            ticks = int(f.read().rsplit(")", 1)[1].split()[19])
        with open("/proc/stat") as f:
            btime = next(int(line.split()[1]) for line in f if line.startswith("btime"))
        return btime + ticks / os.sysconf("SC_CLK_TCK")
    except Exception:
        return 0.0


def process_alive(pid, created: float | None = None, tolerance_s: float = 2.0) -> bool:
    """True only for the SAME live process (guards against PID reuse when created is known)."""
    if not pid:
        return False
    got = process_created(int(pid))
    if got is None:
        return False
    if created and got and abs(got - float(created)) > tolerance_s:
        return False
    return True


def clean_stale(directory: Path | None = None, max_age_s: float = 6 * 3600) -> int:
    """Remove live files of dead processes older than max_age_s (writer-side housekeeping only)."""
    directory = Path(directory or live_dir())
    n = 0
    now = time.time()
    for p in list(directory.glob("wan-*.json")) + list(directory.glob("suite-*.json")) + \
            list(directory.glob(".*.tmp")):
        try:
            if now - p.stat().st_mtime < 60:
                continue
            obj = read_json(p) if p.suffix == ".json" else None
            if obj and process_alive(obj.get("pid"), obj.get("pid_created")):
                continue
            if obj is None or now - p.stat().st_mtime > max_age_s or obj.get("lifecycle") in TERMINAL \
                    or obj.get("state") in ("COMPLETED", "CANCELLED", "FAILED"):
                p.unlink()
                n += 1
        except OSError:
            continue
    return n


# ------------------------------------------------------------------ reader (CMD + Monitor)
def classify(hb: dict | None, now: float | None = None, stalled_after_s: float = 30.0) -> str:
    """running | stalled | finished | failed | cancelled | interrupted | none"""
    if not hb:
        return "none"
    now = now or time.time()
    life = hb.get("lifecycle")
    if life in TERMINAL:
        return life.lower()
    if not process_alive(hb.get("pid"), hb.get("pid_created")):
        return "interrupted"
    age = now - float(hb.get("heartbeat_at") or 0)
    return "stalled" if age > stalled_after_s else "running"


def read_status(directory: Path | None = None, now: float | None = None) -> dict:
    """Everything a monitor needs: the active job (or None), its suite, the last finished job."""
    directory = Path(directory or live_dir())
    now = now or time.time()
    active, last_candidates, suites = None, [], []
    if directory.is_dir():
        for p in directory.glob("wan-*.json"):
            hb = read_json(p)
            if not hb:
                continue
            kind = classify(hb, now)
            hb["_status"] = kind
            hb["_age_s"] = round(now - float(hb.get("heartbeat_at") or now), 1)
            if kind in ("running", "stalled"):
                if active is None or float(hb.get("heartbeat_at") or 0) > float(active.get("heartbeat_at") or 0):
                    if active is not None:
                        last_candidates.append(active)
                    active = hb
            else:
                last_candidates.append(hb)
        last = read_json(directory / "last.json")
        if last:
            last["_status"] = (last.get("lifecycle") or "finished").lower()
            last_candidates.append(last)
        for p in directory.glob("suite-*.json"):
            s = read_json(p)
            if not s:
                continue
            alive = process_alive(s.get("pid"), s.get("pid_created"))
            st = str(s.get("state") or "running").lower()
            if st == "running" and not alive:
                s["state"] = st = "interrupted"
            s["_alive"] = alive
            s["_state"] = st
            suites.append(s)
        ls = read_json(directory / "last-suite.json")
        if ls:
            ls["_alive"] = False
            ls["_state"] = str(ls.get("state") or "finished").lower()
            suites.append(ls)
    last = max(last_candidates, key=lambda h: float(h.get("heartbeat_at") or 0), default=None)
    if last is not None and last.get("_status") == "interrupted":
        last["lifecycle_display"] = "INTERRUPTED"
        last.setdefault("warnings", []).append("the worker process exited without a final heartbeat")
    suite = None
    running = [s for s in suites if s.get("_alive") and s.get("_state") == "running"]
    if active and active.get("bench_id"):
        suite = next((s for s in running if s.get("folder") == active.get("bench_id")), None)
    if suite is None:
        suite = max(running, key=lambda s: float(s.get("heartbeat_at") or 0), default=None)
    last_suite = max((s for s in suites if s is not suite and s.get("_state") != "running"),
                     key=lambda s: float(s.get("heartbeat_at") or 0), default=None)
    state = "idle"
    if active is not None:
        state = active["_status"]
    elif suite is not None:
        state = "between-runs"
    for hb in (active, last):
        if hb is not None:
            hb["_rows"] = stage_rows(hb, now)
    return {"schema": SCHEMA, "now": now, "state": state, "active": active, "suite": suite,
            "last": last, "last_suite": last_suite}


# ------------------------------------------------------------------ robust rates and ETA
class RobustRate:
    """Seconds per unit from interval samples: median window, outlier clipping, regime shift detection."""

    def __init__(self, window: int = 9):
        self.samples: deque = deque(maxlen=window)
        self.ema = None

    def add(self, seconds: float) -> None:
        if seconds is None or seconds <= 0:
            return
        if len(self.samples) >= 3:
            med = statistics.median(self.samples)
            recent = list(self.samples)[-2:] + [seconds]
            if all(x > 2.5 * med for x in recent) or all(x < med / 2.5 for x in recent):
                self.samples.clear()                       # a new regime (e.g. memory pressure began/ended)
                self.samples.extend(recent)
                self.ema = statistics.median(recent)
                return
            seconds = min(max(seconds, med / 3), med * 3)  # clip single outliers
        self.samples.append(seconds)
        self.ema = seconds if self.ema is None else 0.35 * seconds + 0.65 * self.ema

    @property
    def n(self) -> int:
        return len(self.samples)

    def value(self) -> float | None:
        if not self.samples:
            return None
        med = statistics.median(self.samples)
        return 0.5 * med + 0.5 * (self.ema if self.ema is not None else med)

    def spread(self) -> float:
        if len(self.samples) < 2:
            return 0.25
        med = statistics.median(self.samples)
        mad = statistics.median(abs(x - med) for x in self.samples)
        return min(max(1.4826 * mad / max(med, 1e-9), 0.03), 0.6)


class EtaModel:
    """Stage-cost ETA. priors: {state: seconds or None}; step priors per expert under DENOISING_*."""

    def __init__(self, priors: dict | None = None, steps: int = 4, switch_step: int | None = None,
                 blocks: int = 40, prior_basis: str = "", prior_spread: float = 0.25):
        self.priors = dict(priors or {})
        self.steps = max(int(steps or 1), 1)
        self.switch = int(switch_step) if switch_step else max(self.steps // 2, 1)
        self.blocks = blocks
        self.basis = prior_basis
        self.prior_spread = prior_spread
        self.state = "INITIALIZING"
        self.state_t0 = None
        self.durations: dict[str, float] = {}
        self.step_times = {"high": [], "low": []}
        self.block_rate = RobustRate(15)
        self.vae = {"VAE_ENCODING": RobustRate(9), "VAE_DECODING": RobustRate(9)}
        self.vae_prog = {}            # state -> (done, total, t_last)
        self.cur_step = None          # (step, expert, t0)
        self.cur_block = None         # (block, t)
        self.best_pct = 0.0
        self.encode_ratio = None

    # ---- events
    def on_state(self, state: str, now: float) -> None:
        if state == self.state:
            return
        if self.state_t0 is not None:
            self.durations[self.state] = self.durations.get(self.state, 0.0) + max(now - self.state_t0, 0.0)
        if self.state == "VAE_ENCODING" and self.priors.get("VAE_ENCODING"):
            enc = self.durations.get("VAE_ENCODING")
            if enc:
                self.encode_ratio = enc / self.priors["VAE_ENCODING"]
        self.state, self.state_t0 = state, now

    def on_step_begin(self, step: int, expert: str, now: float) -> None:
        self.cur_step = (step, expert or "high", now)
        self.cur_block = None

    def on_step_end(self, seconds: float, expert: str) -> None:
        if seconds and seconds > 0:
            self.step_times.setdefault(expert or "high", []).append(float(seconds))
        self.cur_step = None
        self.cur_block = None

    def on_block(self, block: int, now: float) -> None:
        if self.cur_block is not None and block == self.cur_block[0] + 1:
            self.block_rate.add(now - self.cur_block[1])
        self.cur_block = (block, now)

    def on_vae(self, state: str, done: int, total: int, now: float) -> None:
        prev = self.vae_prog.get(state)
        if prev and done > prev[0]:
            per = (now - prev[2]) / (done - prev[0])
            for _ in range(min(done - prev[0], 3)):
                self.vae[state].add(per)
        self.vae_prog[state] = (done, total, now)

    # ---- estimates
    def _step_seconds(self, expert: str) -> tuple[float | None, bool]:
        """(seconds per step, measured?)"""
        own = self.step_times.get(expert) or []
        other = self.step_times.get("low" if expert == "high" else "high") or []
        if own:
            return statistics.fmean(own[-2:]), True
        if other:
            return statistics.fmean(other[-2:]), True
        if self.block_rate.n >= 4:
            return self.block_rate.value() * self.blocks, True
        p = self.priors.get(f"step_{expert}") or self.priors.get("step")
        return (p, False) if p else (None, False)

    def _stage_remaining(self, state: str, now: float) -> tuple[float | None, float, bool]:
        """(seconds left in state, relative error, measured?)"""
        prior = self.priors.get(state)
        if state in ("DENOISING_HIGH", "DENOISING_LOW"):
            expert = "high" if state == "DENOISING_HIGH" else "low"
            n_steps = self.switch if expert == "high" else self.steps - self.switch
            done = len(self.step_times.get(expert) or [])
            per, measured = self._step_seconds(expert)
            if per is None:
                return None, 1.0, False
            rest_steps = max(n_steps - done, 0)
            cur_left = 0.0
            if self.cur_step is not None and self.cur_step[1] == expert and rest_steps > 0:
                rest_steps -= 1
                if self.block_rate.n >= 3 and self.cur_block is not None:
                    cur_left = self.block_rate.value() * max(self.blocks - 1 - self.cur_block[0], 0)
                else:
                    cur_left = max(per - (now - self.cur_step[2]), 0.05 * per)
            err = (self.block_rate.spread() if measured else self.prior_spread)
            return cur_left + rest_steps * per, err, measured
        if state in ("VAE_ENCODING", "VAE_DECODING"):
            prog = self.vae_prog.get(state)
            rate = self.vae[state]
            if prog and rate.n >= 2 and state == self.state:
                done, total, _ = prog
                return rate.value() * max(total - done, 0), rate.spread(), True
            if prior is not None and state == "VAE_DECODING" and self.encode_ratio:
                prior = prior * min(max(self.encode_ratio ** 0.7, 0.7), 5.0)
        if prior is None:
            return None, 1.0, False
        if state == self.state and self.state_t0 is not None:
            spent = now - self.state_t0
            return max(prior - spent, 0.1 * prior), self.prior_spread, False
        return prior, self.prior_spread, False

    def estimate(self, now: float, elapsed: float, pressure: bool = False) -> dict:
        """remaining_s None = not enough data ("Estimating...")."""
        if self.state in TERMINAL:
            return {"remaining_s": 0.0, "err_s": 0.0, "confidence": "final", "progress_pct": 100.0
                    if self.state == "FINISHED" else self.best_pct, "stage_pct": 100.0, "basis": "finished"}
        try:
            start = PIPELINE.index(self.state)
        except ValueError:
            start = 0
        total, var, measured_s, unknown = 0.0, 0.0, 0.0, []
        for st in PIPELINE[start:]:
            if st == "LOADING_TEXT_ENCODER" and st != self.state:
                continue                      # only exists on a prompt-cache miss
            left, rel, measured = self._stage_remaining(st, now)
            if left is None:
                if st in ("INITIALIZING", "LOADING_TEXT_ENCODER", "ENCODING_PROMPT", "LOADING_VAE", "SAVING"):
                    continue                  # small stages: unknown does not block the estimate
                unknown.append(st)
                continue
            total += left
            var += (rel * left) ** 2
            if measured:
                measured_s += left
        if unknown:
            return {"remaining_s": None, "err_s": None, "confidence": "estimating", "progress_pct": self.best_pct,
                    "stage_pct": self.stage_pct(now), "basis": "waiting for measurements: " + ", ".join(unknown)}
        err = var ** 0.5
        conf = "high" if total and measured_s / total > 0.6 else ("medium" if self.basis.startswith("measured")
                                                                   else "low")
        if pressure:
            err *= 2.0
            conf = "low"
        pct = 100.0 * elapsed / max(elapsed + total, 1e-6)
        pct = min(max(pct, self.best_pct), 99.0)
        self.best_pct = pct
        return {"remaining_s": round(total, 1), "err_s": round(max(err, 0.03 * total, 1.0), 1),
                "confidence": conf, "progress_pct": round(pct, 1), "stage_pct": self.stage_pct(now),
                "basis": ("live measurements" if conf == "high" else (self.basis or "priors"))
                         + ("; memory pressure widens the band" if pressure else "")}

    def stage_pct(self, now: float) -> float | None:
        st = self.state
        if st in ("VAE_ENCODING", "VAE_DECODING"):
            prog = self.vae_prog.get(st)
            if prog and prog[1]:
                return round(100.0 * prog[0] / prog[1], 1)
            return 0.0
        if st in ("DENOISING_HIGH", "DENOISING_LOW"):
            expert = "high" if st == "DENOISING_HIGH" else "low"
            n_steps = self.switch if expert == "high" else self.steps - self.switch
            done = len(self.step_times.get(expert) or [])
            frac = 0.0
            if self.cur_step is not None and self.cur_block is not None:
                frac = (self.cur_block[0] + 1) / self.blocks
            return round(100.0 * min((done + frac) / max(n_steps, 1), 1.0), 1)
        prior = self.priors.get(st)
        if prior and self.state_t0 is not None:
            return round(min(95.0, 100.0 * (now - self.state_t0) / prior), 1)
        return None


def fmt_hms(seconds) -> str:
    if seconds is None:
        return "--:--:--"
    s = int(round(max(float(seconds), 0)))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def fmt_clock(unix: float | None) -> str:
    if not unix:
        return "--:--:--"
    return time.strftime("%H:%M:%S", time.localtime(unix))
