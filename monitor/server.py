"""Nova engine monitor: a local-only dashboard server (http://127.0.0.1:8765).

Samples GPU (nvidia-smi), CPU, RAM, engine process I/O and SSD
temperatures (from the admin logger's ssd-temp.log), and parses benchmark
logs alongside live inference metrics from the Nova chat bridge.
"""

import collections
import csv
import ctypes
import ctypes.wintypes as wt
import glob
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from http.client import HTTPConnection, HTTPException

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.environ.get("NOVA_SCRATCH", os.path.join(HERE, "scratch"))
WAN_TOOLS = os.path.join(os.path.dirname(HERE), "tools")
sys.path.insert(0, WAN_TOOLS)
import wan_live

PORT = int(os.environ.get("NOVA_MONITOR_PORT", "8765"))
CHAT_PORT = int(os.environ.get("NOVA_CHAT_PORT", "18790"))
MODEL_DRIVE = os.environ.get("NOVA_MODEL_DRIVE", "")  # friendly name of the NVMe holding the model (optional)
SSD_LOGS = [os.path.join(HERE, "ssd-temp.log"), os.path.join(SCRATCH, "ssd-temp.log")]
RUN_GLOBS = [
    os.path.join(HERE, "runs", "*.log"),
    os.path.join(HERE, "runs", "*.txt"),
    os.path.join(SCRATCH, "lc", "*.log"),
    os.path.join(SCRATCH, "ab-*.log"),
]
ENGINE_NAMES = ("nova_serve.exe", "long_context.exe", "nova-cuda-probe.exe")
NO_WINDOW = 0x08000000

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
kernel32.OpenProcess.restype = wt.HANDLE
kernel32.CloseHandle.argtypes = [wt.HANDLE]


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", wt.DWORD), ("dwMemoryLoad", wt.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in
                ("ReadOps", "WriteOps", "OtherOps", "ReadBytes", "WriteBytes", "OtherBytes")]


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD)] + [
        (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize",
                                       "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                                       "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                       "PagefileUsage", "PeakPagefileUsage")]


kernel32.GetProcessIoCounters.argtypes = [wt.HANDLE, ctypes.POINTER(IO_COUNTERS)]
kernel32.K32GetProcessMemoryInfo.argtypes = [
    wt.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wt.DWORD,
]


def ram():
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullTotalPhys, m.ullTotalPhys - m.ullAvailPhys


def _ft(f):
    return (f.dwHighDateTime << 32) | f.dwLowDateTime


def system_times():
    idle, kern, user = wt.FILETIME(), wt.FILETIME(), wt.FILETIME()
    kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
    return _ft(idle), _ft(kern) + _ft(user)


def gpu():
    fields = "name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,clocks.sm,fan.speed"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5, creationflags=NO_WINDOW).stdout
    except Exception:
        return None
    parts = [p.strip() for p in out.strip().splitlines()[0].split(",")] if out.strip() else []
    if len(parts) < 8:
        return None

    def num(v):
        try:
            return float(v)
        except ValueError:
            return None
    return {"name": parts[0], "temp_c": num(parts[1]), "util_pct": num(parts[2]),
            "vram_used_mib": num(parts[3]), "vram_total_mib": num(parts[4]),
            "power_w": num(parts[5]), "clock_mhz": num(parts[6]), "fan_pct": num(parts[7])}


def engine_processes():
    try:
        raw = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True,
                             timeout=5, creationflags=NO_WINDOW).stdout
    except Exception:
        return []
    procs = []
    for row in csv.reader(io.StringIO(raw.decode("ascii", "replace"))):
        if len(row) >= 2 and row[0].lower() in ENGINE_NAMES:
            procs.append((row[0], int(row[1])))
    return procs


def process_counters(pid):
    h = kernel32.OpenProcess(0x1000 | 0x0010, False, pid)  # QUERY_LIMITED | VM_READ
    if not h:
        return None
    try:
        io_c, mem = IO_COUNTERS(), PROCESS_MEMORY_COUNTERS()
        mem.cb = ctypes.sizeof(mem)
        if (kernel32.GetProcessIoCounters(h, ctypes.byref(io_c))
                and kernel32.K32GetProcessMemoryInfo(h, ctypes.byref(mem), mem.cb)):
            return io_c.ReadBytes, mem.WorkingSetSize
    finally:
        kernel32.CloseHandle(h)


SSD_ENTRY = re.compile(r"(.+?)=(\d+)C\(max (\d*)\)")


def ssd_log():
    """Newest SSD temperature log: latest reading per disk and model-drive history."""
    logs = [p for p in SSD_LOGS if os.path.exists(p)]
    if not logs:
        return None
    fresh = [p for p in logs if time.time() - os.path.getmtime(p) < 10]
    path = fresh[0] if fresh else max(logs, key=os.path.getmtime)  # prefer the 1 s monitor log
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        lines = f.read().splitlines()[-3000:]
    latest, history, stamp = None, [], None
    day = time.strftime("%Y-%m-%d", time.localtime(os.path.getmtime(path)))
    for line in lines:
        parts = line.split("  ")
        disks = []
        for part in parts[1:]:
            m = SSD_ENTRY.fullmatch(part.strip())
            if m:
                disks.append({"name": m.group(1), "temp_c": int(m.group(2)),
                              "max_c": int(m.group(3)) if m.group(3) else None})
        if not disks:
            continue  # lines from a non-admin logger carry no values
        latest, stamp = disks, parts[0].strip()
        model = next((d for d in disks if MODEL_DRIVE in d["name"]), None)
        if model:
            try:
                t = time.mktime(time.strptime(f"{day} {stamp}", "%Y-%m-%d %H:%M:%S"))
                history.append([t, model["temp_c"]])
            except ValueError:
                pass
    age = time.time() - os.path.getmtime(path)
    return {"path": path, "stamp": stamp, "age_s": age, "disks": latest or [],
            "history": history[-1500:]}


# ---------------------------------------------------------------- benchmark logs

KV = re.compile(r"(\w+)=([^\s,\]]+)")
PROGRESS = re.compile(r"phase=(\w+) completed=(\d+)/(\d+) elapsed_s=([\d.]+)")
STEP = re.compile(r"decode_step=(\d+) .*?seconds=([\d.]+)")
PSTEP = re.compile(r"prefill_step=(\d+) .*?seconds=([\d.]+)")
PROFILE = re.compile(r"(\w+)=([\d.]+)ms")
_run_cache = {}


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_run(path):
    st = os.stat(path)
    key = (path, st.st_mtime, st.st_size)
    if key in _run_cache:
        return _run_cache[key]
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    lines = text.splitlines()
    run = {"name": os.path.basename(path), "path": path, "mtime": st.st_mtime,
           "kind": "unknown", "config": {}, "phases": {}, "prefill_progress": [],
           "decode_ms": [], "profile": {}, "summary": {}, "finished": False}
    s = run["summary"]
    header = next((l for l in lines[:20] if l.startswith("pid=")), None)
    if header:
        run["kind"] = "long_context"
        run["config"] = dict(KV.findall(header))
        for line in lines:
            m = PROGRESS.search(line)
            if m:
                if m.group(1) == "prefill":
                    run["prefill_progress"].append([float(m.group(4)), int(m.group(2)), int(m.group(3))])
                continue
            if "tokens_per_second=" in line:
                kv = dict(KV.findall(line))
                run["phases"][kv.get("phase", "?")] = kv
            if "final_logits_fingerprint" in line:
                run["finished"] = True
        ph = run["phases"]
        cfg = run["config"]
        s["prompt_tokens"] = num(cfg.get("prompt"))
        s["context"] = num(cfg.get("context"))
        if "prefill" in ph:
            s["prefill_tps"] = num(ph["prefill"].get("tokens_per_second"))
            s["prefill_s"] = num(ph["prefill"].get("seconds"))
        elif run["prefill_progress"]:
            t, done, total = run["prefill_progress"][-1]
            s["prefill_tps"] = done / t if t else None
            s["prefill_done"], s["prefill_total"] = done, total
            s["prefill_eta_s"] = (total - done) / s["prefill_tps"] if s["prefill_tps"] else None
        if "first_logits" in ph:
            s["ttft_s"] = (s.get("prefill_s") or 0) + (num(ph["first_logits"].get("seconds")) or 0)
        if "decode" in ph:
            d = ph["decode"]
            s["decode_tps"] = num(d.get("tokens_per_second"))
            s["decode_tokens"] = num(d.get("tokens"))
            s["decode_p50_ms"] = num(d.get("p50_ms"))
            s["decode_p95_ms"] = num(d.get("p95_ms"))
    elif any(l.startswith("config backend=") for l in lines[:3]):
        run["kind"] = "probe"
        run["config"] = dict(KV.findall(next(l for l in lines if l.startswith("config "))))
        prefill = []
        for line in lines:
            m = STEP.search(line)
            if m:
                run["decode_ms"].append(float(m.group(2)) * 1000)
                continue
            m = PSTEP.search(line)
            if m:
                prefill.append(float(m.group(2)))
            elif "prompt_to_first_seconds=" in line:
                s["ttft_s"] = num(dict(KV.findall(line)).get("prompt_to_first_seconds"))
            elif "tok_per_sec=" in line:
                s["decode_tps"] = num(dict(KV.findall(line)).get("tok_per_sec"))
                run["finished"] = True
            elif "per_token_profile" in line:
                run["profile"] = {k: float(v) for k, v in PROFILE.findall(line)}
        if prefill:
            s["prefill_tps"] = len(prefill) / sum(prefill)
            s["prompt_tokens"] = len(prefill)
        steps = run["decode_ms"]
        if steps:
            last = steps[-50:]
            s["last50_tps"] = len(last) / (sum(last) / 1000)
            s["decode_tokens"] = len(steps)
            if not s.get("decode_tps"):
                s["decode_tps"] = len(steps) / (sum(steps) / 1000)
    _run_cache[key] = run
    return run


def runs():
    paths = {p for g in RUN_GLOBS for p in glob.glob(g)}
    out = []
    for p in paths:
        try:
            r = parse_run(p)
        except OSError:
            continue
        if r["kind"] != "unknown":
            out.append(r)
    out.sort(key=lambda r: r["mtime"], reverse=True)
    return out[:40]


# ---------------------------------------------------------------- fast GPU readout (NVML)

class _NvUtil(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _NvMem(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class Nvml:
    """Direct NVML calls: about a millisecond per sample instead of spawning nvidia-smi."""

    def __init__(self):
        self.lib = None
        for path in ("nvml.dll", r"C:\Windows\System32\nvml.dll",
                     r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll"):
            try:
                lib = ctypes.CDLL(path)
                if lib.nvmlInit_v2() == 0:
                    self.lib = lib
                    break
            except OSError:
                continue
        if not self.lib:
            return
        self.handle = ctypes.c_void_p()
        self.lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.handle))
        name = ctypes.create_string_buffer(96)
        self.lib.nvmlDeviceGetName(self.handle, name, 96)
        self.name = name.value.decode(errors="replace")

    def read(self):
        if not self.lib:
            return gpu()
        lib, h = self.lib, self.handle
        util, mem = _NvUtil(), _NvMem()
        temp, power, clock, fan = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
        ok_util = lib.nvmlDeviceGetUtilizationRates(h, ctypes.byref(util)) == 0
        lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem))
        ok_temp = lib.nvmlDeviceGetTemperature(h, 0, ctypes.byref(temp)) == 0
        ok_pow = lib.nvmlDeviceGetPowerUsage(h, ctypes.byref(power)) == 0
        ok_clk = lib.nvmlDeviceGetClockInfo(h, 1, ctypes.byref(clock)) == 0  # SM clock
        ok_fan = lib.nvmlDeviceGetFanSpeed(h, ctypes.byref(fan)) == 0
        return {"name": self.name, "temp_c": temp.value if ok_temp else None,
                "util_pct": util.gpu if ok_util else None,
                "vram_used_mib": mem.used / 2**20, "vram_total_mib": mem.total / 2**20,
                "power_w": power.value / 1000 if ok_pow else None,
                "clock_mhz": clock.value if ok_clk else None, "fan_pct": fan.value if ok_fan else None}


# ---------------------------------------------------------------- latest SSD reading (cheap tail read)

_ssd_now_cache = {}


def ssd_now():
    logs = [p for p in SSD_LOGS if os.path.exists(p)]
    if not logs:
        return None
    fresh = [p for p in logs if time.time() - os.path.getmtime(p) < 10]
    path = fresh[0] if fresh else max(logs, key=os.path.getmtime)
    mtime = os.path.getmtime(path)
    key = (path, mtime)
    if _ssd_now_cache.get("key") != key:
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - 4096))
            tail = f.read().decode("utf-8", "replace").splitlines()
        for line in reversed(tail):
            parts = line.split("  ")
            disks = []
            for part in parts[1:]:
                m = SSD_ENTRY.fullmatch(part.strip())
                if m:
                    disks.append({"name": m.group(1), "temp_c": int(m.group(2)),
                                  "max_c": int(m.group(3)) if m.group(3) else None})
            if disks:
                _ssd_now_cache.update(key=key, value={"stamp": parts[0].strip(), "disks": disks})
                break
    value = _ssd_now_cache.get("value")
    return value and {**value, "age_s": time.time() - mtime}


# ---------------------------------------------------------------- samplers

SAMPLE_S = 1.0 / float(os.environ.get("NOVA_MONITOR_HZ", "10"))
history = collections.deque(maxlen=3600)  # 1 hour, one point per second
live = {}
lock = threading.Lock()
watched_engines = ([], None)


def chat_metrics():
    connection = HTTPConnection("127.0.0.1", CHAT_PORT, timeout=0.5)
    try:
        connection.request("GET", "/metrics")
        response = connection.getresponse()
        if response.status == 200:
            return json.load(response)
    except (OSError, HTTPException, ValueError):
        return None
    finally:
        connection.close()


def chat_history(limit=200):
    """Round 10: last request records from the chat bridge (numbers only)."""
    connection = HTTPConnection("127.0.0.1", CHAT_PORT, timeout=1.0)
    try:
        connection.request("GET", f"/metrics/history?limit={int(limit)}")
        response = connection.getresponse()
        if response.status == 200:
            return json.load(response)
    except (OSError, HTTPException, ValueError):
        return None
    finally:
        connection.close()
    return None


def engine_watcher():
    """tasklist is slow, so the engine process list refreshes on its own thread."""
    global watched_engines
    while True:
        processes = engine_processes()
        chat = chat_metrics()
        pid = chat and chat.get("pid")
        if pid and not any(p == pid for _, p in processes):
            processes.append((chat["executable"], pid))
        watched_engines = processes, chat
        time.sleep(1.0)


def sampler():
    nv = Nvml()
    prev_sys = system_times()
    reads = {}  # pid -> deque of (t, read bytes) over the last second
    next_t = time.time()
    last_hist = 0.0
    while True:
        next_t += SAMPLE_S
        time.sleep(max(0.0, next_t - time.time()))
        now = time.time()
        idle, total = system_times()
        d_total = total - prev_sys[1]
        # CPU % over at least ~250 ms of summed core time (100 ns units), else it is noise
        if d_total >= 2_500_000:
            live_cpu = 100.0 * (1 - (idle - prev_sys[0]) / d_total)
            prev_sys = (idle, total)
        else:
            live_cpu = live.get("cpu_pct")
        ram_total, ram_used = ram()
        engine_pids, chat = watched_engines
        chat_pid = chat and chat.get("pid")
        procs, read_rate = [], None if chat_pid else 0.0
        tracked = {pid for _, pid in engine_pids}
        for pid in reads.keys() - tracked:
            del reads[pid]
        for name, pid in engine_pids:
            c = process_counters(pid)
            if not c:
                continue
            rb, ws = c
            q = reads.setdefault(pid, collections.deque())
            if q and rb < q[-1][1]:
                q.clear()
            q.append((now, rb))
            while len(q) > 2 and now - q[0][0] > 1.0:
                q.popleft()
            span = q[-1][0] - q[0][0]
            rate = (q[-1][1] - q[0][1]) / span if span > 0 else 0.0
            if pid == chat_pid:
                read_rate = rate
            elif not chat_pid:
                read_rate += rate
            procs.append({"name": name, "pid": pid, "read_mb_s": rate / 1e6,
                          "read_total_gb": rb / 1e9, "working_set_gb": ws / 2**30})
        g = nv.read()
        read_mb_s = None if read_rate is None else read_rate / 1e6
        sample = {"t": now, "cpu_pct": live_cpu, "ram_used_gb": ram_used / 2**30,
                  "ram_total_gb": ram_total / 2**30, "engine_read_mb_s": read_mb_s,
                  "engine_read_pid": chat_pid,
                  "gpu": g, "engines": procs}
        with lock:
            live.clear()
            live.update(sample)
            if now - last_hist >= 1.0:
                last_hist = now
                history.append({"t": now, "cpu": live_cpu, "ram": ram_used / 2**30,
                                "read": read_mb_s, "read_pid": chat_pid,
                                "gpu_util": g and g["util_pct"], "gpu_temp": g and g["temp_c"],
                                "vram": g and g["vram_used_mib"] and g["vram_used_mib"] / 1024,
                                "engine": bool(procs)})


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=HERE, **k)

    def end_headers(self):
        # The page changes while we work on it; never let the browser reuse an old copy.
        if self.path == "/index.html":
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *a):
        pass

    def send_json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def stream(self):
        """Server-sent events: one live sample every SAMPLE_S seconds until the page closes."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        last = None
        try:
            while True:
                with lock:
                    sample = dict(live)
                if sample and sample["t"] != last:
                    last = sample["t"]
                    sample["ssd"] = ssd_now()
                    self.wfile.write(b"data: " + json.dumps(sample).encode() + b"\n\n")
                    self.wfile.flush()
                time.sleep(SAMPLE_S / 4)
        except (ConnectionError, OSError):
            return

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/video":
            return self.send_json(wan_live.read_status())
        if path == "/wan_live_card.js":
            with open(os.path.join(WAN_TOOLS, "wan_live_card.js"), "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/api/stream"):
            return self.stream()
        if self.path.startswith("/api/history"):
            return self.send_json(chat_history() or {"records": [], "unavailable": True})
        if self.path.startswith("/api/state"):
            with lock:
                state = {"live": dict(live), "history": list(history)}
            try:
                state["ssd"] = ssd_log()
            except OSError:
                state["ssd"] = None  # the temperature logger has the file locked
            state["runs"] = runs()
            state["chat"] = watched_engines[1]
            state["now"] = time.time()
            return self.send_json(state)
        if self.path in ("/", ""):
            self.path = "/index.html"
        if self.path not in ("/index.html",):
            self.send_error(404)
            return
        return super().do_GET()


def main():
    threading.Thread(target=engine_watcher, daemon=True).start()
    threading.Thread(target=sampler, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Nova monitor on http://127.0.0.1:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
