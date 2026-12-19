"""Shared settings and helpers for the Nova multimodal controller (stdlib only)."""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

NOVA = Path(__file__).resolve().parents[1]
MM = Path(__file__).resolve().parent
DATA = Path(os.environ.get("NOVA_MM_DATA", NOVA / "outputs" / "multimodal"))
CONFIG_FILE = Path(os.environ.get("NOVA_MM_CONFIG", MM / "config.json"))
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

def find_uv() -> str:
    """uv from PATH, else the WinGet install (processes started from Explorer may lack the WinGet PATH entry)."""
    import glob
    import shutil

    found = shutil.which("uv")
    if found:
        return found
    pattern = os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\astral-sh.uv_*\uv.exe")
    hits = sorted(glob.glob(pattern))
    return hits[-1] if hits else "uv"


UV = find_uv()

DEFAULTS = {
    "port": 18800,
    "text_url": "http://127.0.0.1:18790",
    # Command that starts the Round 10.3 text engine; {mode} is the mode Nova had before the swap.
    "text_start": ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                   str(NOVA / "tools" / "nova-start.ps1"), "{mode}"],
    "text_default_mode": "off",
    "text_start_timeout": 420,
    "text_stop_timeout": 60,
    # if_was_running: bring Qwen4 back only when the controller took the GPU from it.
    "restore_text": "if_was_running",
    # Unload Qwen4 after this many seconds without chat traffic through the controller (0 = never);
    # the next chat request on http://127.0.0.1:18800/v1 loads it again. Hermes must use that URL.
    "idle_unload_seconds": 60,
    "uv_cache": str(NOVA / ".omni-cache"),
    "workers": {
        "image": [UV, "run", "--no-project", "--python", "3.12", "--script",
                  str(MM / "workers" / "image_worker.py")],
        "video": [UV, "run", "--no-project", "--python", "3.12", "--script",
                  str(MM / "workers" / "video_worker.py")],
    },
    "worker_start_timeout": 900,     # first run builds the uv environment
    "cancel_grace": 20,              # seconds a worker gets to stop by itself before it is killed
    "job_timeout": {"image": 1800, "edit": 1800, "video": 5400, "chain": 7200},
    "max_attempts": 2,
    "min_free_vram_gb": 6.5,         # refuse to start a worker while something else holds the GPU
    "enhance_prompts": "chain",      # off | chain | all  (rewrite by Qwen4 before the swap)
    "image": {"mode": "staged", "turbo": True, "steps": 4, "full_steps": 40, "full_cfg": 4.0,
              "resolution": 1024, "edit_resolution": 1024},
    "video": {"lightx2v": True, "frames": 81, "fps": 16, "steps": 4, "width": 832, "height": 480,
              "blocks_per_group": 1, "fp8_matmul": False,
              # Round V11: quality (default, exact, unchanged) | balanced | turbo-fp8 (approximate) | auto;
              # a request may override it with "speed_profile". quality_pref bounds the auto profile.
              "speed_profile": "quality", "quality_pref": "exact",
              # Round V1-V10: extra tools\wan_video.py flags, e.g. ["--engine", "baseline"] or
              # ["--profile", "detailed"]; empty = optimized engine with light telemetry.
              "engine_args": [],
              "stall_seconds": 1200,          # no block/step/stage progress for this long -> stalled
              "no_heartbeat_seconds": 900,    # heartbeat file not refreshed for this long -> hung
              "stall_action": "kill",         # kill | ignore
              # requeue a video job after a controller restart only when there was no reboot and
              # no GPU driver error during it (video_guard.recovery_decision); False = never
              "requeue_after_restart": True},
    "monitor_origin": "http://127.0.0.1:8765",
}


def deep_merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in (extra or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Path | None = None) -> dict:
    path = path or CONFIG_FILE
    user = {}
    if path.is_file():
        user = json.loads(path.read_text(encoding="utf-8"))
    return deep_merge(DEFAULTS, user)


def now() -> float:
    return time.time()


def atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


class Log:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *parts):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(p) for p in parts)
        with self.lock:
            try:
                print(line, flush=True)
            except Exception:
                pass
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")


# ------------------------------------------------------------ resources
class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def ram() -> dict:
    if sys.platform != "win32":
        return {}
    st = _MemStatus()
    st.dwLength = ctypes.sizeof(st)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    gb = 2 ** 30
    return {"total_gb": round(st.ullTotalPhys / gb, 2), "free_gb": round(st.ullAvailPhys / gb, 2),
            "used_gb": round((st.ullTotalPhys - st.ullAvailPhys) / gb, 2), "load_pct": st.dwMemoryLoad}


def gpu() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
            creationflags=NO_WINDOW).stdout.strip().splitlines()[0]
        name, used, total, util, temp, power = [x.strip() for x in out.split(",")]
        num = lambda x: float(x) if x.replace(".", "", 1).isdigit() else None  # noqa: E731
        return {"name": name, "vram_used_gb": round(float(used) / 1024, 2),
                "vram_total_gb": round(float(total) / 1024, 2),
                "vram_free_gb": round((float(total) - float(used)) / 1024, 2),
                "util_pct": num(util), "temp_c": num(temp), "power_w": num(power)}
    except Exception as error:
        return {"error": str(error)}


def process_alive(pid: int) -> bool:
    if not pid:
        return False
    if sys.platform == "win32":
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))  # QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def kill_tree(pid: int) -> None:
    """Kill a worker and everything it started (uv -> python): frees all its RAM and VRAM."""
    if not pid:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, creationflags=NO_WINDOW)
    else:
        try:
            os.kill(pid, 9)
        except OSError:
            pass


# ------------------------------------------------------------ protocol
PREFIX = "@@NOVA@@ "


def encode_event(event: dict) -> str:
    return PREFIX + json.dumps(event, ensure_ascii=False)


def decode_event(line: str):
    line = line.rstrip("\r\n")
    if not line.startswith(PREFIX):
        return None
    try:
        return json.loads(line[len(PREFIX):])
    except ValueError:
        return None


# ------------------------------------------------------------ sizes
VIDEO_SIZES = {  # (width, height) for 480p-class Wan output; all multiples of 16
    "16:9": (832, 480), "9:16": (480, 832), "1:1": (624, 624), "4:3": (720, 544), "3:4": (544, 720),
    "3:2": (768, 512), "2:3": (512, 768), "21:9": (960, 416),
}
VIDEO_720 = {"16:9": (1280, 720), "9:16": (720, 1280), "1:1": (960, 960)}
IMAGE_ASPECTS = {"landscape": "16:9", "portrait": "9:16", "square": "1:1"}


def image_size(aspect: str, resolution: int = 1024) -> tuple[int, int]:
    """Width/height with about resolution^2 pixels for an aspect like '16:9' (multiples of 32)."""
    aspect = IMAGE_ASPECTS.get(aspect, aspect)
    try:
        a, b = (float(x) for x in aspect.split(":"))
    except ValueError:
        a, b = 1.0, 1.0
    ratio = a / b
    h = (resolution * resolution / ratio) ** 0.5
    w = h * ratio
    return max(256, int(round(w / 32)) * 32), max(256, int(round(h / 32)) * 32)


def video_size(aspect: str, resolution: str = "480p") -> tuple[int, int]:
    aspect = IMAGE_ASPECTS.get(aspect, aspect)
    if resolution == "720p" and aspect in VIDEO_720:
        return VIDEO_720[aspect]
    return VIDEO_SIZES.get(aspect, VIDEO_SIZES["16:9"])


def guess_aspect(prompt: str, default: str = "1:1") -> str:
    """Pick an aspect from words in the request (English and Russian)."""
    p = (prompt or "").lower()
    rules = [
        (("portrait orientation", "vertical", "phone wallpaper", "story", "full-body", "full body",
          "вертикал", "портретн", "в полный рост", "обои на телефон", "сторис"), "9:16"),
        (("landscape", "panorama", "wide shot", "cinematic", "widescreen", "banner", "wallpaper",
          "пейзаж", "панорам", "широкоформат", "кинематограф", "баннер", "обои"), "16:9"),
        (("square", "avatar", "icon", "logo", "profile picture", "квадрат", "аватар", "иконк", "логотип"), "1:1"),
        (("portrait", "headshot", "close-up of a face", "портрет"), "3:4"),
    ]
    for words, aspect in rules:
        if any(w in p for w in words):
            return aspect
    return default
