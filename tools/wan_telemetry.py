"""Round V1: video performance telemetry for the Wan 2.2 I2V engine.

Two levels, both safe for the production path:

  light     (default)  host timers (perf_counter) per stage/step, CUDA events per stage and
                       per diffusion step, current stage/step/block, a heartbeat thread that
                       samples memory, RAM, page faults, disk, GPU sensors and Windows shared
                       GPU memory every few seconds. No extra CUDA synchronisation: events are
                       resolved lazily (event.query()) or at points the pipeline already syncs.
  detailed  (opt-in)   additionally CUDA events around every transformer block and around
                       self-attention, cross-attention and FFN inside each block, plus the
                       GPU bubble between consecutive blocks (time the compute stream waited
                       for weights). Resolved once per diffusion step.

Outputs per job (next to the video):
  <name>.perf.jsonl     one JSON object per event/sample (stage, step, block, heartbeat, summary)
  <name>.perf.md        readable report
  <name>.heartbeat.json latest heartbeat (atomic rewrite), read by the controller for stall detection

The module imports torch lazily and works without CUDA (CPU tests, mock runs).

Round V16 (2026-12-20): stage stack + lifecycle state machine (wan_live), 0.5 s live heartbeat, live
mirror in outputs/wan/live for the CMD dashboard (wan_console) and Nova Monitor, stage-cost ETA.
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

GB = 2 ** 30


class SharedMemoryOversubscribed(RuntimeError):
    """The process spilled into Windows shared GPU memory (driver sysmem fallback)."""


# ------------------------------------------------------------------ Windows probes
class _PerfInfo(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("CommitTotal", ctypes.c_size_t), ("CommitLimit", ctypes.c_size_t),
                ("CommitPeak", ctypes.c_size_t), ("PhysicalTotal", ctypes.c_size_t),
                ("PhysicalAvailable", ctypes.c_size_t), ("SystemCache", ctypes.c_size_t),
                ("KernelTotal", ctypes.c_size_t), ("KernelPaged", ctypes.c_size_t),
                ("KernelNonpaged", ctypes.c_size_t), ("PageSize", ctypes.c_size_t),
                ("HandleCount", ctypes.c_ulong), ("ProcessCount", ctypes.c_ulong), ("ThreadCount", ctypes.c_ulong)]


def system_memory() -> dict:
    """Physical RAM and system commit (Windows GetPerformanceInfo), else psutil."""
    out = {}
    if sys.platform == "win32":
        try:
            info = _PerfInfo()
            info.cb = ctypes.sizeof(info)
            if ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info), info.cb):
                page = info.PageSize
                out.update(ram_total_gb=round(info.PhysicalTotal * page / GB, 2),
                           ram_avail_gb=round(info.PhysicalAvailable * page / GB, 2),
                           commit_gb=round(info.CommitTotal * page / GB, 2),
                           commit_limit_gb=round(info.CommitLimit * page / GB, 2))
        except Exception:
            pass
    if not out:
        try:
            import psutil

            vm = psutil.virtual_memory()
            out.update(ram_total_gb=round(vm.total / GB, 2), ram_avail_gb=round(vm.available / GB, 2))
        except Exception:
            pass
    return out


def process_memory(pid: int | None = None) -> dict:
    try:
        import psutil

        p = psutil.Process(pid or os.getpid())
        mi = p.memory_info()
        out = {"rss_gb": round(mi.rss / GB, 2)}
        for name in ("private", "pagefile", "num_page_faults", "peak_wset"):
            if hasattr(mi, name):
                v = getattr(mi, name)
                out[name if name == "num_page_faults" else name + "_gb"] = v if name == "num_page_faults" \
                    else round(v / GB, 2)
        return out
    except Exception:
        return {}


def disk_io() -> dict:
    try:
        import psutil

        d = psutil.disk_io_counters()
        return {"read_gb": round(d.read_bytes / GB, 2), "write_gb": round(d.write_bytes / GB, 2)}
    except Exception:
        return {}


class GpuProcessMemory:
    """Windows PDH counters "\\GPU Process Memory(pid_<PID>_*)\\Dedicated Usage" and "Shared Usage".

    Shared Usage > 0 for a CUDA process means its allocations landed in system RAM through the
    WDDM/driver sysmem fallback: every kernel touching that memory goes over PCIe. This is the
    signal the profiler uses to detect oversubscription. Returns {} where PDH is unavailable.
    """

    PDH_FMT_LARGE = 0x00000400
    PDH_MORE_DATA = 0x800007D2

    class _Value(ctypes.Structure):
        _fields_ = [("CStatus", ctypes.c_ulong), ("pad", ctypes.c_ulong), ("largeValue", ctypes.c_longlong)]

    class _Item(ctypes.Structure):
        pass

    # ctypes freezes the layout after assignment. Both PDH readers share it.
    _Item._fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _Value)]

    def __init__(self, pid: int | None = None):
        self.pid = pid or os.getpid()
        self.ok = False
        if sys.platform != "win32":
            return
        try:
            self.pdh = ctypes.windll.pdh
            self.query = ctypes.c_void_p()
            if self.pdh.PdhOpenQueryW(None, None, ctypes.byref(self.query)) != 0:
                return
            self.counters = {}
            for key, name in (("dedicated", "Dedicated Usage"), ("shared", "Shared Usage")):
                h = ctypes.c_void_p()
                path = f"\\GPU Process Memory(pid_{self.pid}_*)\\{name}"
                if self.pdh.PdhAddEnglishCounterW(self.query, path, None, ctypes.byref(h)) == 0:
                    self.counters[key] = h
            self.ok = bool(self.counters)
            self.pdh.PdhCollectQueryData(self.query)
        except Exception:
            self.ok = False

    def _sum(self, handle) -> int | None:
        size = ctypes.c_ulong(0)
        count = ctypes.c_ulong(0)
        rc = self.pdh.PdhGetFormattedCounterArrayW(handle, self.PDH_FMT_LARGE, ctypes.byref(size),
                                                   ctypes.byref(count), None) & 0xFFFFFFFF
        if rc not in (0, self.PDH_MORE_DATA) or size.value == 0:
            return None
        buf = ctypes.create_string_buffer(size.value)
        rc = self.pdh.PdhGetFormattedCounterArrayW(handle, self.PDH_FMT_LARGE, ctypes.byref(size),
                                                   ctypes.byref(count), buf)
        if rc != 0:
            return None
        items = ctypes.cast(buf, ctypes.POINTER(GpuProcessMemory._Item))
        return sum(items[i].FmtValue.largeValue for i in range(count.value) if items[i].FmtValue.CStatus in (0, 1))

    def sample(self) -> dict:
        if not self.ok:
            return {}
        try:
            if self.pdh.PdhCollectQueryData(self.query) != 0:
                return {}
            out = {}
            for key, h in self.counters.items():
                v = self._sum(h)
                if v is not None:
                    out[f"gpu_{key}_gb"] = round(v / GB, 3)
            return out
        except Exception:
            return {}


def nvidia_smi() -> dict:
    """Temperature, power, utilisation, clocks and PCIe link (one nvidia-smi call, ~50-150 ms)."""
    fields = ("utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total,clocks.sm,clocks.mem,"
              "pcie.link.gen.current,pcie.link.width.current,clocks_throttle_reasons.active")
    try:
        line = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=5,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip().splitlines()[0]
        vals = [v.strip() for v in line.split(",")]
        keys = ("util_pct", "temp_c", "power_w", "smi_used_mb", "smi_total_mb", "sm_mhz", "mem_mhz",
                "pcie_gen", "pcie_width", "throttle")

        def num(x):
            try:
                return float(x)
            except ValueError:
                return x if x and x != "[N/A]" else None

        return dict(zip(keys, (num(v) for v in vals)))
    except Exception:
        return {}


def cuda_memory() -> dict:
    if "torch" not in sys.modules:
        return {}
    import torch

    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return {}
    out = {"alloc_gb": round(torch.cuda.memory_allocated() / GB, 3),
           "reserved_gb": round(torch.cuda.memory_reserved() / GB, 3),
           "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / GB, 3),
           "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / GB, 3)}
    try:
        free, total = torch.cuda.mem_get_info()   # driver query, no stream synchronisation
        out.update(dev_free_gb=round(free / GB, 3), dev_total_gb=round(total / GB, 3))
    except Exception:
        pass
    return out


def allocator_stats() -> dict:
    if "torch" not in sys.modules:
        return {}
    import torch

    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return {}
    s = torch.cuda.memory_stats()
    keep = ("num_alloc_retries", "num_ooms", "num_device_alloc", "num_device_free",
            "allocation.all.allocated", "segment.all.current", "inactive_split_bytes.all.current")
    out = {k: s.get(k) for k in keep if k in s}
    out["fragmentation_gb"] = round((s.get("reserved_bytes.all.current", 0)
                                     - s.get("allocated_bytes.all.current", 0)) / GB, 3)
    return out


# ------------------------------------------------------------------ profiler
class _Ev:
    """A CUDA event pair (or None on CPU) plus host timestamps."""

    __slots__ = ("name", "kind", "meta", "t0", "t1", "e0", "e1")

    def __init__(self, name, kind, meta):
        self.name, self.kind, self.meta = name, kind, meta
        self.t0 = time.perf_counter()
        self.t1 = None
        self.e0 = self.e1 = None


_OPS = {"self_attn": "Self-attention", "cross_attn": "Cross-attention", "ffn": "Feed-forward (FFN)",
        "qkv": "QKV projection", "rope": "RoPE"}


class Telemetry:
    """Collects timings and samples for one video job. Thread-safe for the heartbeat thread.

    Round V16: nested stages are a stack (leaving a child stage restores the parent: the bug where the
    heartbeat said stage=vae_encode during diffusion), a monotonic lifecycle state machine (wan_live.ORDER),
    a 0.5 s live heartbeat (cheap fields every tick, memory probes every 1-2 s, nvidia-smi on its own
    thread), the stage-cost ETA (wan_live.EtaModel), and a live mirror in outputs/wan/live for the CMD
    dashboard and Nova Monitor. The per-job heartbeat keeps every V1 key (stage, step, block, ...)."""

    def __init__(self, out_base: str | Path | None, level: str = "light", heartbeat_s: float = 5.0,
                 smi_every_s: float = 15.0, shared_limit_gb: float | None = 0.5,
                 on_shared: str = "warn", job: str = "", stall_s: float = 900.0, log=print,
                 live: bool = True, live_s: float = 0.5, run_info: dict | None = None, demo: bool = False,
                 origin_wall: float | None = None):
        import wan_live

        self._wl = wan_live
        self.level = level if level in ("off", "light", "detailed") else "light"
        self.base = Path(out_base) if out_base else None
        self.log = log
        self.job = job
        self.t_start = time.perf_counter()
        self.wall_start = time.time()
        self.origin_wall = origin_wall or self.wall_start     # process start (INITIALIZING) when known
        self.lock = threading.Lock()
        self.state = {"stage": "init", "detail": "", "step": None, "steps": None, "block": None,
                      "blocks": None, "expert": None}
        self.last_progress = time.time()
        self.records: list[dict] = []
        self.stage_times: dict[str, dict] = {}
        self.step_times: list[dict] = []
        self.block_times: list[dict] = []
        self.counters = {"h2d_bytes": 0, "h2d_ms": 0.0, "d2h_bytes": 0, "fp8_dequant_calls": 0,
                         "fp8_dequant_bytes": 0, "gpu_wait_ms": 0.0}
        self.samples = 0
        self.peaks = {"gpu_shared_gb": 0.0, "gpu_dedicated_gb": 0.0, "rss_gb": 0.0, "commit_gb": 0.0,
                      "temp_c": 0.0, "power_w": 0.0, "alloc_gb": 0.0, "reserved_gb": 0.0}
        self.flags: list[str] = []
        self.warnings: list[str] = []
        self.shared_limit_gb = shared_limit_gb
        self.on_shared = on_shared            # warn | abort
        self.stall_s = stall_s
        self.oversubscribed = None
        self._pending: list[_Ev] = []
        self._open: list[_Ev] = []
        self._block_ev: list[tuple] = []
        self._fh = None
        self._hb_path = None
        self._gpm = None
        self._stop = threading.Event()
        self._thread = None
        self._smi_thread = None
        self._smi_every = smi_every_s
        self._hb_every = heartbeat_s
        # ---- V16 live state
        self.live = bool(live) and self.level != "off"
        self.live_s = max(float(live_s), 0.2)
        self.run_info = dict(run_info or {})
        self.demo = demo
        self._stack: list[tuple[str, str]] = []       # open context stages (name, detail)
        self._phase = ("init", "")                    # last stage set outside a context
        self.lifecycle = "INITIALIZING"
        self.lifecycle_at = self.origin_wall
        self.stage_log: list[dict] = [{"state": "INITIALIZING", "t0": self.origin_wall, "t1": None}]
        self._step_started = False
        self.failed_in = None
        self.eta_model = wan_live.EtaModel()
        self._sample_cache: dict = {}
        self._smi_cache: dict = {}
        self._pid_created = wan_live.process_created()
        self._live_path = None
        self.result: dict | None = None
        self.pressure = {"level": "ok", "reasons": []}
        self.last_hb: dict | None = None             # latest heartbeat (in-process CMD dashboard reads it)
        self.final_result: dict | None = None
        if self.base and self.level != "off":
            self.base.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(str(self.base) + ".perf.jsonl", "a", encoding="utf-8")
            self._hb_path = Path(str(self.base) + ".heartbeat.json")
        if self.live:
            d = wan_live.live_dir()
            self._live_path = d / f"wan-{os.getpid()}.json"
            try:
                wan_live.clean_stale(d)
            except Exception:
                pass

    # -------------------------------------------------------------- plumbing
    @property
    def enabled(self) -> bool:
        return self.level != "off"

    @property
    def detailed(self) -> bool:
        return self.level == "detailed"

    def _cuda(self):
        if "torch" not in sys.modules:
            return None
        import torch

        return torch if torch.cuda.is_available() and torch.cuda.is_initialized() else None

    def write(self, rec: dict) -> None:
        rec.setdefault("t", round(time.perf_counter() - self.t_start, 4))
        with self.lock:
            self.records.append(rec) if rec.get("type") != "sample" else None
            if self._fh:
                self._fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                self._fh.flush()

    def _event(self):
        torch = self._cuda()
        if torch is None:
            return None
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def _resolve(self, force: bool = False) -> None:
        """Turn finished CUDA event pairs into GPU milliseconds; never blocks unless force."""
        keep = []
        for ev in self._pending:
            if ev.e1 is None:
                continue
            if not force and not ev.e1.query():
                keep.append(ev)
                continue
            try:
                if force:
                    ev.e1.synchronize()
                ev.meta["gpu_ms"] = round(ev.e0.elapsed_time(ev.e1), 2)
            except Exception:
                pass
            self.write({"type": ev.kind, "name": ev.name, "host_ms": round((ev.t1 - ev.t0) * 1000, 2), **ev.meta})
            if ev.kind == "stage":
                self.stage_times.setdefault(ev.name, {})["gpu_ms"] = ev.meta.get("gpu_ms")
            elif ev.kind == "step":
                for s in self.step_times:
                    if s["step"] == ev.meta.get("step"):
                        s["gpu_ms"] = ev.meta.get("gpu_ms")
        self._pending = keep

    # -------------------------------------------------------------- V16 lifecycle
    def _effective(self) -> tuple[str, str]:
        """Innermost open stage that maps to a lifecycle state, else the last phase."""
        wl = self._wl
        for name, detail in reversed(self._stack):
            if wl.canonical(name, self.state.get("expert"), self._step_started) is not None:
                return name, detail
        return self._phase

    def _sync_lifecycle(self) -> None:
        """Call with self.lock held."""
        wl = self._wl
        name, detail = self._effective()
        self.state["stage"] = name
        self.state["detail"] = detail
        st = wl.canonical(name, self.state.get("expert"), self._step_started)
        if st is None or st == self.lifecycle:
            return
        if st not in wl.TERMINAL and wl.INDEX[st] < wl.INDEX[self.lifecycle]:
            return                                    # monotonic: never go back to an earlier state
        self._transition(st)

    def _transition(self, st: str) -> None:
        now = time.time()
        if self.stage_log and self.stage_log[-1]["t1"] is None:
            self.stage_log[-1]["t1"] = now
        self.stage_log.append({"state": st, "t0": now, "t1": now if st in self._wl.TERMINAL else None})
        if st in self._wl.TERMINAL and self.lifecycle not in self._wl.TERMINAL:
            self.failed_in = self.lifecycle
        self.lifecycle = st
        self.lifecycle_at = now
        try:
            self.eta_model.on_state(st, now)
        except Exception:
            pass

    def set_lifecycle(self, st: str, detail: str | None = None) -> None:
        """Explicit lifecycle hint (e.g. LOADING_TEXT_ENCODER on a prompt-cache miss)."""
        with self.lock:
            if st in self._wl.TERMINAL or self._wl.INDEX.get(st, -1) > self._wl.INDEX[self.lifecycle]:
                self._transition(st)
            if detail is not None:
                self.state["detail"] = detail
        self.last_progress = time.time()

    def set_priors(self, priors: dict, steps: int, switch_step: int | None, basis: str = "",
                   spread: float = 0.25) -> None:
        """Install the stage-cost ETA model (keeps what was already measured in this run)."""
        old = self.eta_model
        m = self._wl.EtaModel(priors, steps=steps, switch_step=switch_step, prior_basis=basis, prior_spread=spread)
        m.state, m.state_t0, m.durations = old.state, old.state_t0, old.durations
        if m.state_t0 is None:
            m.state, m.state_t0 = self.lifecycle, self.lifecycle_at
        self.eta_model = m

    def warn(self, msg: str) -> None:
        with self.lock:
            if msg not in self.warnings:
                self.warnings.append(msg)
                self.warnings = self.warnings[-8:]

    def progress(self, **kw) -> None:
        with self.lock:
            stage = kw.pop("stage", None)
            detail = kw.pop("detail", None)
            self.state.update(kw)
            if stage is not None:
                self._phase = (stage, detail or "")
                self._sync_lifecycle()
            elif detail is not None:
                self.state["detail"] = detail
            if "expert" in kw:
                self._sync_lifecycle()
        self.last_progress = time.time()

    def vae_progress(self, kind: str, done: int, total: int, eta_s: float | None = None, tile: int | None = None,
                     tiles: int | None = None, chunk: int | None = None, chunks: int | None = None) -> None:
        now = time.time()
        with self.lock:
            self.state.update(vae_kind=kind, vae_done=done, vae_total=total, vae_eta_s=eta_s and round(eta_s, 1),
                              vae_tile=tile, vae_tiles=tiles, vae_chunk=chunk, vae_chunks=chunks,
                              op=f"VAE {kind} tile {tile}/{tiles}" if tile else f"VAE {kind}")
            self.state["detail"] = f"VAE {kind} {done}/{total}"
        try:
            self.eta_model.on_vae("VAE_ENCODING" if kind == "encode" else "VAE_DECODING", done, total, now)
        except Exception:
            pass
        self.last_progress = now

    # -------------------------------------------------------------- stages and steps
    @contextmanager
    def stage(self, name: str, detail: str = "", gpu: bool = True):
        ev = _Ev(name, "stage", {"detail": detail})
        with self.lock:
            self._stack.append((name, detail))
            self._sync_lifecycle()
        self.last_progress = time.time()
        if gpu and self.enabled:
            ev.e0 = self._event()
        self.write({"type": "stage_begin", "name": name, "detail": detail})
        try:
            yield ev
        finally:
            ev.t1 = time.perf_counter()
            if ev.e0 is not None:
                ev.e1 = self._event()
            with self.lock:
                for i in range(len(self._stack) - 1, -1, -1):       # pop this stage (and anything it left open)
                    if self._stack[i][0] == name:
                        del self._stack[i:]
                        break
                self._sync_lifecycle()                              # restore the parent stage
            self.last_progress = time.time()
            host = round(ev.t1 - ev.t0, 3)
            self.stage_times.setdefault(name, {})
            self.stage_times[name]["host_s"] = round(self.stage_times[name].get("host_s", 0) + host, 3)
            self.stage_times[name]["count"] = self.stage_times[name].get("count", 0) + 1
            if ev.e1 is not None:
                self._pending.append(ev)
            else:
                self.write({"type": "stage", "name": name, "host_ms": round(host * 1000, 2), **ev.meta})
            self._resolve()

    def mark(self, name: str, seconds: float, **meta) -> None:
        """Record a host-measured duration measured elsewhere (e.g. worker startup)."""
        self.stage_times.setdefault(name, {})["host_s"] = round(seconds, 3)
        self.write({"type": "stage", "name": name, "host_ms": round(seconds * 1000, 2), **meta})
        if name == "t5_load":                 # wan_text: encoder weights are in, the encode itself starts now
            self.set_lifecycle("ENCODING_PROMPT")

    def step_begin(self, step: int, steps: int, expert: str = "") -> None:
        self._step = _Ev(f"step{step}", "step", {"step": step, "steps": steps, "expert": expert})
        if self.enabled:
            self._step.e0 = self._event()
        with self.lock:
            self._step_started = True
            self.state.update(step=step, steps=steps, expert=expert, block=None, op=None)
            self._sync_lifecycle()
        try:
            self.eta_model.on_step_begin(step, expert, time.time())
        except Exception:
            pass
        self.last_progress = time.time()

    def step_end(self) -> dict | None:
        ev = getattr(self, "_step", None)
        if ev is None:
            return None
        ev.t1 = time.perf_counter()
        if ev.e0 is not None:
            ev.e1 = self._event()
        rec = {"step": ev.meta["step"], "steps": ev.meta["steps"], "expert": ev.meta["expert"],
               "host_s": round(ev.t1 - ev.t0, 3)}
        self.step_times.append(rec)
        try:
            self.eta_model.on_step_end(rec["host_s"], ev.meta["expert"])
        except Exception:
            pass
        if ev.e1 is not None:
            self._pending.append(ev)
        self._step = None
        if self.detailed:
            self._resolve_blocks()
        self._resolve()
        self.last_progress = time.time()
        return rec

    # -------------------------------------------------------------- blocks (wan_blocks / wan_stream call these)
    def block_begin(self, index: int, blocks: int) -> None:
        self.state["block"] = index
        self.state["blocks"] = blocks
        now = time.time()
        self.last_progress = now
        try:
            self.eta_model.on_block(index, now)
        except Exception:
            pass
        if self.detailed:
            self._blk = [index, self._event(), {}]

    def block_part(self, part: str, which: str) -> None:
        """part in self_attn|cross_attn|ffn|qkv|rope; which = begin|end. The current operation is tracked at
        every level (one dict store); CUDA events only at the detailed level."""
        if which == "begin":
            self.state["op"] = _OPS.get(part, part)
        if self.detailed and getattr(self, "_blk", None) is not None:
            self._blk[2].setdefault(part, [None, None])[0 if which == "begin" else 1] = self._event()

    def block_end(self, index: int) -> None:
        if self.detailed and getattr(self, "_blk", None) is not None:
            idx, e0, parts = self._blk
            self._block_ev.append((idx, e0, self._event(), parts, self.state.get("step"), self.state.get("expert")))
            self._blk = None

    def _resolve_blocks(self) -> None:
        if not self._block_ev:
            return
        try:
            self._block_ev[-1][2].synchronize()   # detailed mode only: one sync per diffusion step
        except Exception:
            return
        prev_end = None
        for idx, e0, e1, parts, step, expert in self._block_ev:
            rec = {"type": "block", "block": idx, "step": step, "expert": expert,
                   "gpu_ms": round(e0.elapsed_time(e1), 2)}
            self.counters["gpu_compute_ms"] = self.counters.get("gpu_compute_ms", 0.0) + rec["gpu_ms"]
            if prev_end is not None:
                rec["bubble_ms"] = round(prev_end.elapsed_time(e0), 2)
                self.counters["gpu_wait_ms"] += max(rec["bubble_ms"], 0.0)
            for part, (b, e) in parts.items():
                if b is not None and e is not None:
                    rec[part + "_ms"] = round(b.elapsed_time(e), 2)
                    if part in ("self_attn", "cross_attn"):           # V19.1: attention time for the report
                        self.counters["attn_ms"] = self.counters.get("attn_ms", 0.0) + rec[part + "_ms"]
            self.block_times.append(rec)
            self.write(rec)
            prev_end = e1
        self._block_ev = []

    def count(self, key: str, value: float) -> None:
        with self.lock:
            self.counters[key] = self.counters.get(key, 0) + value

    # -------------------------------------------------------------- heartbeat
    def start_heartbeat(self) -> None:
        if not self.enabled or self._thread:
            return
        self._gpm = GpuProcessMemory()
        self._thread = threading.Thread(target=self._heartbeat_loop, name="wan-heartbeat", daemon=True)
        self._thread.start()
        self._smi_thread = threading.Thread(target=self._smi_loop, name="wan-smi", daemon=True)
        self._smi_thread.start()

    def _smi_loop(self) -> None:
        every = min(self._smi_every, 3.0) if self.live else self._smi_every
        while not self._stop.is_set():
            s = nvidia_smi()
            if s:
                s["smi_at"] = round(time.time(), 1)
                self._smi_cache = s
            if self._stop.wait(every):
                return

    def sample(self, with_smi: bool = False, heavy: bool = True) -> dict:
        s = {"type": "sample", "wall": round(time.time(), 1)}
        with self.lock:
            s.update(self.state)
        s.update(cuda_memory())
        s.update(system_memory())
        if heavy:
            s.update(process_memory())
            s.update(disk_io())
            if self._gpm:
                s.update(self._gpm.sample())
        else:
            for k in ("rss_gb", "private_gb", "pagefile_gb", "num_page_faults", "peak_wset_gb", "read_gb",
                      "write_gb", "gpu_dedicated_gb", "gpu_shared_gb"):
                if k in self._sample_cache:
                    s[k] = self._sample_cache[k]
        if with_smi:
            s.update(self._smi_cache or nvidia_smi())
        for k in self.peaks:
            v = s.get(k)
            if isinstance(v, (int, float)) and v > self.peaks[k]:
                self.peaks[k] = v
        return s

    def _heartbeat_loop(self) -> None:
        last_rec = time.time()
        last_heavy = 0.0
        last_cheap = 0.0
        tick = self.live_s if self.live else self._hb_every
        while not self._stop.wait(tick):
            now = time.time()
            try:
                record = now - last_rec >= self._hb_every - 1e-3
                if record or now - last_cheap >= 1.0 or not self._sample_cache:
                    heavy = record or now - last_heavy >= 2.0
                    s = self.sample(with_smi=True, heavy=heavy)
                    last_cheap = now
                    if heavy:
                        last_heavy = now
                    self._sample_cache = s
                else:
                    s = dict(self._sample_cache)
                    with self.lock:
                        s.update(self.state)
                    s["wall"] = round(now, 1)
                s["since_progress_s"] = round(now - self.last_progress, 1)
                s["stalled"] = s["since_progress_s"] > self.stall_s
                shared = s.get("gpu_shared_gb")
                baseline = self.state.get("shared_baseline_gb")
                if shared is not None and baseline is not None:
                    self.state["shared_growth_gb"] = round(max(0,shared-baseline),3)
                if (shared is not None and self.shared_limit_gb is not None and shared > self.shared_limit_gb
                        and self.oversubscribed is None):
                    self.oversubscribed = shared
                    msg = (f"process uses {shared:.2f} GB of Windows shared GPU memory (limit "
                           f"{self.shared_limit_gb} GB): check growth over staging baseline for possible spill")
                    self.flags.append(msg)
                    self.warn(msg)
                    self.log(f"WARNING {msg}")
                    self.write({"type": "flag", "msg": msg})
                if record:
                    last_rec = now
                    self.samples += 1
                    self.write(s)
                self._write_heartbeat(s)
            except Exception:
                continue

    def eta_snapshot(self, sample: dict | None = None) -> dict:
        now = time.time()
        s = sample or self._sample_cache or {}
        pressure = self.pressure.get("level") in ("tight", "critical") or \
            (s.get("gpu_shared_gb") or 0) > 1.3 or (s.get("ram_avail_gb") is not None and s.get("ram_avail_gb") < 1.0)
        try:
            est = self.eta_model.estimate(now, now - self.origin_wall, pressure=pressure)
        except Exception as error:      # never let the ETA break the heartbeat
            est = {"remaining_s": None, "err_s": None, "confidence": "estimating", "progress_pct": None,
                   "stage_pct": None, "basis": f"ETA error {type(error).__name__}"}
        return est

    def heartbeat_dict(self, s: dict) -> dict:
        wl = self._wl
        hb = dict(s)
        now = time.time()
        est = self.eta_snapshot(s)
        if s.get("stage") == "interpolate":
            est = dict(est, remaining_s=s.get("rife_eta_s"), basis="RIFE measured pairs", confidence="low")
        with self.lock:
            stack = list(self._stack)
            stages_done = {}
            for rec in self.stage_log:
                if rec["t1"] is not None and rec["state"] not in wl.TERMINAL:
                    stages_done[rec["state"]] = round(stages_done.get(rec["state"], 0.0) + rec["t1"] - rec["t0"], 2)
            parent = None
            if len(stack) >= 2:
                parent = stack[-2][0]
            elif stack:
                parent = self._phase[0]
            warnings = list(self.warnings)
            pressure = dict(self.pressure)
            c = self.counters
            xfer = {"h2d_gib": round(c.get("h2d_bytes", 0) / 2**30, 2),
                    "h2d_host_s": round(c.get("h2d_host_ms", 0.0) / 1000, 1),
                    "gpu_compute_s": round(c["gpu_compute_ms"] / 1000, 1) if c.get("gpu_compute_ms") else None,
                    "gpu_wait_s": round(c.get("gpu_wait_ms", 0.0) / 1000, 2) if c.get("gpu_compute_ms") else None}
        block = hb.get("block")
        rem = est.get("remaining_s")
        hb.update(
            type="heartbeat", schema=wl.SCHEMA, demo=self.demo, job=self.job, pid=os.getpid(),
            pid_created=self._pid_created, elapsed_s=round(now - self.origin_wall, 1),
            engine_elapsed_s=round(time.perf_counter() - self.t_start, 1), flags=self.flags[-5:],
            lifecycle=self.lifecycle, lifecycle_label=wl.LABELS.get(self.lifecycle, self.lifecycle),
            lifecycle_since=round(self.lifecycle_at, 2), parent_stage=parent, failed_in=self.failed_in,
            child_stage=stack[-1][0] if stack else None, operation=hb.get("op"),
            block_display=(block + 1) if isinstance(block, int) else None,
            stages_done=stages_done, heartbeat_at=round(now, 2), last_progress_at=round(self.last_progress, 2),
            started_at=round(self.origin_wall, 2), warnings=warnings, pressure=pressure,
            eta_s=rem, eta_err_s=est.get("err_s"), eta_basis=est.get("basis"), eta_confidence=est.get("confidence"),
            progress_pct=est.get("progress_pct"), stage_pct=est.get("stage_pct"),
            finish_at=round(now + rem, 1) if rem is not None else None,
            transfer=xfer,
            **{k: v for k, v in self.run_info.items() if k not in ("type",)})
        if self.result is not None:
            hb["result"] = self.result
        return hb

    def _write_heartbeat(self, s: dict) -> None:
        if not self._hb_path and not self._live_path:
            return
        hb = self.heartbeat_dict(s)
        self.last_hb = hb
        if self._hb_path:
            self._wl.write_json(self._hb_path, hb)
        if self._live_path:
            hb["heartbeat_file"] = str(self._hb_path) if self._hb_path else None
            self._wl.write_json(self._live_path, hb)

    def check(self) -> None:
        """Called by the main thread at block/step boundaries: abort on oversubscription if configured."""
        if self.oversubscribed is not None and self.on_shared == "abort":
            raise SharedMemoryOversubscribed(
                f"aborted: {self.oversubscribed:.2f} GB spilled into shared GPU memory (see heartbeat); "
                "lower the resolution/frames or the chunk size, or close GPU-heavy apps")

    # -------------------------------------------------------------- finish
    def finish(self, ok: bool, error: str | None = None, meta: dict | None = None, cancelled: bool = False,
               result: dict | None = None) -> dict:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        try:
            self._resolve(force=True)
            if self.detailed:
                self._resolve_blocks()
        except Exception:
            pass
        final = self.sample(with_smi=True) if self.enabled else {}
        summary = {"type": "summary", "ok": ok, "error": error, "total_s": round(time.perf_counter() - self.t_start, 2),
                   "stages": self.stage_times, "steps": self.step_times, "counters": self.counters,
                   "peaks": self.peaks, "allocator": allocator_stats(), "flags": self.flags, "meta": meta or {},
                   "final_sample": final}
        if self.block_times:
            by_part = {}
            for rec in self.block_times:
                for k, v in rec.items():
                    if k.endswith("_ms") and isinstance(v, (int, float)):
                        by_part.setdefault(k, []).append(v)
            summary["blocks"] = {k: {"mean": round(sum(v) / len(v), 2), "max": round(max(v), 2), "n": len(v)}
                                 for k, v in by_part.items()}
        self.write(summary)
        if self._fh:
            self._fh.close()
            self._fh = None
        if self.base:
            try:
                Path(str(self.base) + ".perf.md").write_text(render_report(summary, self.job), encoding="utf-8")
            except OSError:
                pass
        with self.lock:
            self._transition("FINISHED" if ok else ("CANCELLED" if cancelled else "FAILED"))
            self._stack.clear()
        self.result = {"ok": ok, "error": error, "total_s": summary["total_s"],
                       "peak_vram_gb": self.peaks.get("alloc_gb"), "peak_reserved_gb": self.peaks.get("reserved_gb"),
                       "peak_shared_gb": self.peaks.get("gpu_shared_gb"), "peak_rss_gb": self.peaks.get("rss_gb"),
                       "stages": {k: v.get("host_s") for k, v in self.stage_times.items()},
                       **(result or {})}
        legacy = "finished" if ok else ("cancelled" if cancelled else "failed")
        hb_src = {**(self._sample_cache or {}), **self.state, **final, "stage": legacy, "ok": ok, "error": error}
        hb_src.pop("type", None)
        hb = self.heartbeat_dict(hb_src)
        hb.update(stage=legacy, ok=ok, error=error, eta_s=0.0 if ok else None,
                  progress_pct=100.0 if ok else hb.get("progress_pct"), stage_pct=100.0 if ok else hb.get("stage_pct"))
        self.last_hb = hb
        if self._hb_path:
            self._wl.write_json(self._hb_path, hb)
        if self._live_path:
            hb["heartbeat_file"] = str(self._hb_path) if self._hb_path else None
            self._wl.write_json(self._live_path.with_name("last.json"), hb)
            try:
                self._live_path.unlink()
            except OSError:
                self._wl.write_json(self._live_path, hb)
        return summary


def render_report(s: dict, job: str = "") -> str:
    lines = [f"# Wan video performance report {job}", "",
             f"Result: {'OK' if s.get('ok') else 'FAILED'}" + (f" ({s.get('error')})" if s.get("error") else ""),
             f"Total: {s.get('total_s')} s", "", "All values below are MEASURED by the profiler unless marked.", "",
             "## Stages", "", "| Stage | Host s | GPU ms | Count |", "|---|---:|---:|---:|"]
    for name, v in (s.get("stages") or {}).items():
        lines.append(f"| {name} | {v.get('host_s', '')} | {v.get('gpu_ms', '')} | {v.get('count', 1)} |")
    lines += ["", "## Diffusion steps", "", "| Step | Expert | Host s | GPU ms |", "|---:|---|---:|---:|"]
    for v in s.get("steps") or []:
        lines.append(f"| {v.get('step')}/{v.get('steps')} | {v.get('expert', '')} | {v.get('host_s')} | {v.get('gpu_ms', '')} |")
    if s.get("blocks"):
        lines += ["", "## Transformer blocks (detailed profiling)", "", "| Metric | Mean ms | Max ms | N |",
                  "|---|---:|---:|---:|"]
        for k, v in s["blocks"].items():
            lines.append(f"| {k} | {v['mean']} | {v['max']} | {v['n']} |")
    lines += ["", "## Peaks", ""] + [f"- {k}: {v}" for k, v in (s.get("peaks") or {}).items()]
    lines += ["", "## Counters", ""] + [f"- {k}: {v}" for k, v in (s.get("counters") or {}).items()]
    lines += ["", "## CUDA allocator", ""] + [f"- {k}: {v}" for k, v in (s.get("allocator") or {}).items()]
    if s.get("flags"):
        lines += ["", "## Warnings", ""] + [f"- {f}" for f in s["flags"]]
    if s.get("meta"):
        lines += ["", "## Run settings", "", "```json", json.dumps(s["meta"], ensure_ascii=False, indent=1, default=str),
                  "```"]
    return "\n".join(lines) + "\n"


class NullTelemetry(Telemetry):
    def __init__(self):
        super().__init__(None, level="off")
