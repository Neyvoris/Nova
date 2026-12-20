"""Round V19.1 (EXPERIMENTAL, off by default): warm the OS file cache with the next expert while the current one
denoises, so the low-noise expert's first step does not wait for lazy safetensors page-ins from disk.

MEASURED context (2026-12-20 runs, 832x480x49): the first step of each expert is 3-9 s slower than the second
(the experts are memory-mapped; their pages are read from disk during the first forward), and the swap itself
(release + load_low) took 8.6 s. With 31.8 GB of RAM and the high expert resident (~14.6 GB), the logs show
28-31 GB RAM in use during the high steps: there is usually NOT room for a second 14.6 GB file in the cache.
Reading it anyway would evict the running expert's pages and cause the paging this engine avoids. Therefore:

  * starts only when available RAM >= file size + keep_free_gb (default 6 GB) at the moment it would start;
  * reads sequentially in 64 MB chunks on a low-priority daemon thread (no GPU work, no extra process memory:
    the data only lands in the Windows standby/file cache);
  * stops as soon as available RAM drops below keep_free_gb, or when the swap begins.
It never loads both experts as Python/torch objects. Whether it helps must be MEASURED (bench A/B).
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

CHUNK = 64 * 2**20


def ram_avail_gb() -> float | None:
    try:
        import psutil

        return psutil.virtual_memory().available / 2**30
    except Exception:
        return None


def should_start(file_bytes: int, avail_gb: float | None, keep_free_gb: float = 6.0) -> tuple[bool, str]:
    """Pure decision (CPU-testable)."""
    if avail_gb is None:
        return False, "available RAM unknown"
    need = file_bytes / 2**30 + keep_free_gb
    if avail_gb < need:
        return False, f"{avail_gb:.1f} GB available < {need:.1f} GB (file + {keep_free_gb:.0f} GB reserve)"
    return True, f"{avail_gb:.1f} GB available >= {need:.1f} GB"


class Prefetcher:
    def __init__(self, paths: list[Path], keep_free_gb: float = 6.0, log=print):
        self.paths = [Path(p) for p in paths if p and Path(p).is_file()]
        self.keep_free_gb = keep_free_gb
        self.log = log
        self.stop_ev = threading.Event()
        self.thread = None
        self.stats = {"started": False, "bytes": 0, "seconds": 0.0, "stopped_why": None}

    def start(self) -> bool:
        total = sum(p.stat().st_size for p in self.paths)
        ok, why = should_start(total, ram_avail_gb(), self.keep_free_gb)
        if not ok:
            self.stats["stopped_why"] = f"not started: {why}"
            self.log(f"Expert prefetch not started ({why})")
            return False
        self.stats["started"] = True
        self.thread = threading.Thread(target=self._run, name="wan-expert-prefetch", daemon=True)
        self.thread.start()
        self.log(f"Expert prefetch started ({why})")
        return True

    def _run(self) -> None:
        t0 = time.perf_counter()
        try:
            for p in self.paths:
                with open(p, "rb", buffering=0) as f:
                    while not self.stop_ev.is_set():
                        avail = ram_avail_gb()
                        if avail is not None and avail < self.keep_free_gb:
                            self.stats["stopped_why"] = f"RAM available {avail:.1f} GB < {self.keep_free_gb} GB"
                            return
                        b = f.read(CHUNK)
                        if not b:
                            break
                        self.stats["bytes"] += len(b)
                if self.stop_ev.is_set():
                    self.stats["stopped_why"] = "swap started"
                    return
            self.stats["stopped_why"] = "complete"
        except OSError as error:
            self.stats["stopped_why"] = f"{type(error).__name__}: {error}"
        finally:
            self.stats["seconds"] = round(time.perf_counter() - t0, 2)

    def stop(self) -> dict:
        self.stop_ev.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        self.stats["gib"] = round(self.stats["bytes"] / 2**30, 2)
        return dict(self.stats)
