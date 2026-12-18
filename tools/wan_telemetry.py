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

    def __init__(self, pid: int | None = None):
        self.pid = pid or os.getpid()
        self.ok = False
        if sys.platform != "win32":
            return
        try:
            self.pdh = ctypes.windll.pdh
            GpuProcessMemory._Item._fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", GpuProcessMemory._Value)]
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


class Telemetry:
    """Collects timings and samples for one video job. Thread-safe for the heartbeat thread."""

    def __init__(self, out_base: str | Path | None, level: str = "light", heartbeat_s: float = 5.0,
                 smi_every_s: float = 15.0, shared_limit_gb: float | None = 0.5,
                 on_shared: str = "warn", job: str = "", stall_s: float = 900.0, log=print):
        self.level = level if level in ("off", "light", "detailed") else "light"
        self.base = Path(out_base) if out_base else None
        self.log = log
        self.job = job
        self.t_start = time.perf_counter()
        self.wall_start = time.time()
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
        self._smi_every = smi_every_s
        self._hb_every = heartbeat_s
        if self.base and self.level != "off":
            self.base.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(str(self.base) + ".perf.jsonl", "a", encoding="utf-8")
            self._hb_path = Path(str(self.base) + ".heartbeat.json")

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

    def progress(self, **kw) -> None:
        with self.lock:
            self.state.update(kw)
        self.last_progress = time.time()

    # -------------------------------------------------------------- stages and steps
    @contextmanager
    def stage(self, name: str, detail: str = "", gpu: bool = True):
        ev = _Ev(name, "stage", {"detail": detail})
        self.progress(stage=name, detail=detail)
        if gpu and self.enabled:
            ev.e0 = self._event()
        self.write({"type": "stage_begin", "name": name, "detail": detail})
        try:
            yield ev
        finally:
            ev.t1 = time.perf_counter()
            if ev.e0 is not None:
                ev.e1 = self._event()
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

    def step_begin(self, step: int, steps: int, expert: str = "") -> None:
        self._step = _Ev(f"step{step}", "step", {"step": step, "steps": steps, "expert": expert})
        if self.enabled:
            self._step.e0 = self._event()
        self.progress(step=step, steps=steps, expert=expert, block=None)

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
        self.last_progress = time.time()
        if self.detailed:
            self._blk = [index, self._event(), {}]

    def block_part(self, part: str, which: str) -> None:
        """part in self_attn|cross_attn|ffn|qkv|rope; which = begin|end (detailed level only)."""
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
            if prev_end is not None:
                rec["bubble_ms"] = round(prev_end.elapsed_time(e0), 2)
                self.counters["gpu_wait_ms"] += max(rec["bubble_ms"], 0.0)
            for part, (b, e) in parts.items():
                if b is not None and e is not None:
                    rec[part + "_ms"] = round(b.elapsed_time(e), 2)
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

    def sample(self, with_smi: bool = False) -> dict:
        s = {"type": "sample", "wall": round(time.time(), 1)}
        s.update(self.state)
        s.update(cuda_memory())
        s.update(system_memory())
        s.update(process_memory())
        s.update(disk_io())
        if self._gpm:
            s.update(self._gpm.sample())
        if with_smi:
            s.update(nvidia_smi())
        for k in self.peaks:
            v = s.get(k)
            if isinstance(v, (int, float)) and v > self.peaks[k]:
                self.peaks[k] = v
        return s

    def _heartbeat_loop(self) -> None:
        last_smi = 0.0
        while not self._stop.wait(self._hb_every):
            now = time.time()
            smi = now - last_smi >= self._smi_every
            if smi:
                last_smi = now
            s = self.sample(with_smi=smi)
            s["since_progress_s"] = round(now - self.last_progress, 1)
            s["stalled"] = s["since_progress_s"] > self.stall_s
            self.samples += 1
            shared = s.get("gpu_shared_gb")
            if (shared is not None and self.shared_limit_gb is not None and shared > self.shared_limit_gb
                    and self.oversubscribed is None):
                self.oversubscribed = shared
                msg = (f"process uses {shared:.2f} GB of Windows shared GPU memory (limit "
                       f"{self.shared_limit_gb} GB): the driver is spilling VRAM to system RAM over PCIe")
                self.flags.append(msg)
                self.log(f"WARNING {msg}")
                self.write({"type": "flag", "msg": msg})
            self.write(s)
            self._write_heartbeat(s)

    def _write_heartbeat(self, s: dict) -> None:
        if not self._hb_path:
            return
        hb = dict(s)
        hb.update(type="heartbeat", job=self.job, pid=os.getpid(), elapsed_s=round(time.perf_counter() - self.t_start, 1),
                  flags=self.flags[-5:])
        tmp = self._hb_path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(hb, ensure_ascii=False, default=str), encoding="utf-8")
            os.replace(tmp, self._hb_path)
        except OSError:
            pass

    def check(self) -> None:
        """Called by the main thread at block/step boundaries: abort on oversubscription if configured."""
        if self.oversubscribed is not None and self.on_shared == "abort":
            raise SharedMemoryOversubscribed(
                f"aborted: {self.oversubscribed:.2f} GB spilled into shared GPU memory (see heartbeat); "
                "lower the resolution/frames or the chunk size, or close GPU-heavy apps")

    # -------------------------------------------------------------- finish
    def finish(self, ok: bool, error: str | None = None, meta: dict | None = None) -> dict:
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
        if self._hb_path:
            self._write_heartbeat({**self.state, "stage": "finished" if ok else "failed", "ok": ok, "error": error})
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
