"""Round V9: stability guard for video jobs (stdlib only, used by controller.py).

Incident 1218-102400-e7f3 (2026-12-18, 1280x720x81, Hermes):
  10:24:59 attempt 1 starts; text encoder peaks at 10.71 GiB on an 8 GiB card; the high expert is
           ready at 10:25:28 and no diffusion step is ever logged;
  11:05:20 nvlddmkm Event 153 (GPU error) - the worker is still "running";
  11:21:00 the controller restarts, recover() REQUEUES the job (attempts 1 < max_attempts 2);
  11:21:45 attempt 2 starts the same oversubscribing configuration;
  11:22:11 last heartbeat of Windows; Kernel-Power 41 (BugcheckCode 0, PowerButtonTimestamp
           11:23:02), EventLog 6008 "unexpected shutdown" -> machine reset.

This module decides, from evidence only:
  * whether an interrupted video job may be requeued after a controller restart
    (never after a reboot during the job, never after GPU driver errors during the job),
  * whether a crashed attempt may be retried in-process (not after GPU driver errors),
  * whether a running attempt is stalled (heartbeat file written by tools/wan_telemetry.py),
  * a block-aware ETA.
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
GPU_PROVIDERS = ("nvlddmkm", "Display")          # nvlddmkm 13/14/153..., Display 4101 (TDR recovered)


def boot_time() -> float:
    """Unix time of the last Windows boot (GetTickCount64), else 0."""
    if sys.platform != "win32":
        return 0.0
    try:
        ms = ctypes.windll.kernel32.GetTickCount64
        ms.restype = ctypes.c_ulonglong
        return time.time() - ms() / 1000.0
    except Exception:
        return 0.0


def gpu_events_since(since: float, until: float | None = None, timeout: float = 15) -> list[dict]:
    """GPU driver events in the Windows System log between two unix times (wevtutil, read-only)."""
    if sys.platform != "win32" or not since:
        return []
    start = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(since))
    cond = f"TimeCreated[@SystemTime>='{start}.000Z']"
    if until:
        cond += f" and TimeCreated[@SystemTime<='{time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(until))}.999Z']"
    providers = " or ".join(f"@Name='{p}'" for p in GPU_PROVIDERS)
    query = f"*[System[Provider[{providers}] and {cond}]]"
    try:
        out = subprocess.run(["wevtutil", "qe", "System", f"/q:{query}", "/f:xml", "/c:50"],
                             capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW,
                             encoding="utf-8", errors="replace").stdout
    except Exception:
        return []
    events = []
    for chunk in out.split("</Event>"):
        if "<EventID" not in chunk:
            continue
        try:
            eid = int(chunk.split("<EventID", 1)[1].split(">", 1)[1].split("<", 1)[0])
            prov = chunk.split("Provider Name='", 1)[1].split("'", 1)[0]
            when = chunk.split("SystemTime='", 1)[1].split("'", 1)[0]
        except (IndexError, ValueError):
            continue
        if prov == "Display" and eid != 4101:
            continue
        events.append({"provider": prov, "id": eid, "time": when})
    return events


def recovery_decision(job: dict, max_attempts: int, now: float | None = None,
                      boot: float | None = None, events: list | None = None, allow_requeue: bool = True) -> dict:
    """What recover() should do with a job found 'running' after a controller restart."""
    now = now or time.time()
    started = job.get("started") or job.get("created") or now
    boot = boot_time() if boot is None else boot
    if events is None:
        events = gpu_events_since(started) if job.get("kind") in ("video", "chain") else []
    reasons = []
    if boot and boot > started:
        reasons.append(f"Windows restarted during the job (boot at {time.strftime('%H:%M:%S', time.localtime(boot))})")
    if events:
        kinds = sorted({f"{e['provider']} {e['id']}" for e in events})
        reasons.append(f"GPU driver errors during the job: {', '.join(kinds)}")
    video = job.get("kind") in ("video", "chain")
    if video and reasons:
        return {"requeue": False, "kind": "gpu_failure" if events else "system_reset",
                "reason": "; ".join(reasons) + ". Not requeued automatically: resubmit it after checking the "
                          "settings (resolution/frames) and the GPU", "events": events}
    if job.get("attempts", 0) >= max_attempts or job.get("cancel_requested") or not allow_requeue:
        return {"requeue": False, "kind": "interrupted", "reason": "interrupted by a controller restart",
                "events": events}
    return {"requeue": True, "kind": "interrupted", "reason": "requeued after a clean controller restart",
            "events": events}


def retry_allowed(job: dict, error_kind: str, attempt_started: float) -> tuple[bool, str, list]:
    """In-process retry after a worker error: never for video after GPU driver events."""
    if job.get("kind") not in ("video", "chain"):
        return True, "", []
    if error_kind in ("resources", "stall", "gpu_failure"):
        return False, f"{error_kind} errors are not retried automatically", []
    if error_kind in ("crash", "timeout", "error", "oom"):
        events = gpu_events_since(attempt_started - 5)
        if events:
            kinds = sorted({f"{e['provider']} {e['id']}" for e in events})
            return False, f"GPU driver errors during the attempt ({', '.join(kinds)}); not retried", events
        if error_kind == "oom":
            return False, "out of memory under the VRAM hard cap is deterministic at the same settings", []
    return True, "", []


def heartbeat_path(out: str | None) -> Path | None:
    if not out:
        return None
    p = Path(out)
    return p.with_suffix("").with_name(p.with_suffix("").name + ".heartbeat.json")


def read_heartbeat(path: Path | None) -> dict | None:
    if not path:
        return None
    try:
        hb = json.loads(path.read_text(encoding="utf-8"))
        hb["_age_s"] = round(time.time() - path.stat().st_mtime, 1)
        return hb
    except (OSError, ValueError):
        return None


def stall_reason(hb: dict | None, attempt_started: float, now: float, stall_s: float,
                 no_heartbeat_s: float) -> str | None:
    """None when healthy. A missing heartbeat only counts once the worker should have produced one."""
    if hb is None:
        if now - attempt_started > no_heartbeat_s:
            return f"no heartbeat for {int(now - attempt_started)} s since the attempt started"
        return None
    if hb.get("stage") in ("finished", "failed"):
        return None
    if hb.get("_age_s", 0) > no_heartbeat_s:
        return f"heartbeat not updated for {int(hb['_age_s'])} s (worker hung or the machine is thrashing)"
    since = hb.get("since_progress_s")
    if since is not None and since > stall_s:
        where = f"stage {hb.get('stage')}, step {hb.get('step')}/{hb.get('steps')}, block {hb.get('block')}"
        return f"no progress for {int(since)} s at {where}"
    return None


def block_eta(job: dict, hb: dict | None, stats: dict) -> float | None:
    """Remaining seconds of the denoise stage from measured step times and the current block."""
    if not hb or not job.get("steps"):
        return None
    step, steps = job.get("step") or 0, job["steps"]
    per = None
    if step and job.get("denoise_started") is not None and job.get("step_time") is not None:
        per = (job["step_time"] - job["denoise_started"]) / max(step, 1)
    elif stats.get("video:denoise") and steps:
        per = stats["video:denoise"] / steps
    if not per:
        return None
    frac = 0.0
    if hb.get("block") is not None and hb.get("blocks"):
        frac = (hb["block"] + 1) / hb["blocks"]
    return round(max(per * (steps - step) - per * frac, 0.0), 1)


def summarize_heartbeat(hb: dict | None) -> dict | None:
    if not hb:
        return None
    keep = ("stage", "step", "steps", "block", "blocks", "expert", "alloc_gb", "reserved_gb", "dev_free_gb",
            "gpu_dedicated_gb", "gpu_shared_gb", "rss_gb", "ram_avail_gb", "commit_gb", "temp_c", "power_w",
            "util_pct", "since_progress_s", "stalled", "flags", "_age_s", "pcie_gen", "pcie_width",
            # Round V15: live ETA, profile and VAE tile progress written by tools\\wan_video.py
            "detail", "eta_s", "eta_err_s", "eta_basis", "progress_pct", "elapsed_s", "profile", "optimizations",
            "approximate", "vae_done", "vae_total", "vae_eta_s")
    return {k: hb.get(k) for k in keep if hb.get(k) is not None}


def wait_vram_released(gpu_fn, need_gb: float, timeout: float = 30.0) -> float | None:
    """After the video worker exits, wait (bounded) until the driver reports the VRAM free again."""
    deadline = time.time() + timeout
    free = None
    while time.time() < deadline:
        g = gpu_fn()
        if "error" in g:
            return None
        free = g.get("vram_free_gb")
        if free is not None and free >= need_gb:
            return free
        time.sleep(1.0)
    return free
