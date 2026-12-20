"""Round V17: adaptive memory manager for the Wan video engine (RAM + dedicated/shared VRAM).

What the 2026-12-20 runs MEASURED (832x480x49, identical inputs, see VIDEO-ENGINE-V16-V18.md):

                                   V15 auto (00:23)      Sage INT8 + FP8 (01:03)
  RAM used before anything loaded  9.1 / 31.8 GB         28.9 / 31.8 GB
  nvidia-smi VRAM used at load     2167 MiB              5895 MiB   (own process 0.63 GiB in both)
  RAM available during VAE encode  17.7 GB               0.02-0.9 GB, then ~12 GB
  own dedicated VRAM during encode 6.44 GiB              4.85-5.12 GiB
  own shared GPU memory            1.08 GiB (flat)       1.5 -> 2.6 GiB
  system commit                    52 GB                 77-79 GB
  VAE encode / decode              18.3 s / 27.3 s       185.4 s / 102.5 s   (same tile plan 480x480/2t)

So in the slow run another process held ~3.7 GiB more VRAM and ~19 GB more RAM. cudaMemGetInfo under
WDDM still reported 6.4 GiB free (it reports the budget WDDM is willing to give, not what is physically
free), the governor set the same 6.44 GiB cap, and WDDM placed ~1.5 GiB of the VAE's working set in
shared (system) memory: the VAE convolutions, which are bandwidth-bound, then read part of their
tensors over PCIe 4.0 x8. Hard page faults were high only in the first seconds of the encode (881k in
5 s) and near zero afterwards, so the steady slowdown is PCIe access to shared memory, not disk paging.
The ~1.08 GiB of "shared usage" present in BOTH runs from the start is NOT spill: it is the pinned
staging buffers (2 x 0.356 GiB) plus CUDA host allocations. Only growth above that baseline is spill.

This manager (never closes apps, never touches the pagefile, the driver or the registry):
  * measures RAM, commit, own/other VRAM (nvidia-smi total minus own dedicated from the PDH counter),
    the CUDA allocator (allocated vs reserved = reclaimable cache) and shared-memory growth;
  * computes a PHYSICAL VRAM budget (total - other processes - reserve) next to the governor's budget;
  * before each stage: assesses pressure (ok / tight / critical) with reasons, logs and publishes them
    (CMD dashboard + Nova Monitor), drops the allocator cache when that helps (before the VAE), and
    tells the caller how much VRAM a VAE tile plan or residency promotion may really use;
  * limits pinned memory (pinned pages cannot be paged out) when RAM is short;
  * names the biggest RAM/VRAM consumers once per run (names only) so a slow run can be explained.
"""
from __future__ import annotations

import gc
import os
import subprocess
import time

GiB = 2 ** 30
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
EXPERT_RAM_GB = 14.6          # one FP8 expert + LightX2V LoRA (file sizes)
WDDM_RESERVE_GB = 0.25        # left for the compositor / driver on top of what others hold right now
SHARED_SPILL_GB = 0.5         # shared-memory growth above the run's own baseline that counts as spill


def level_rank(level: str) -> int:
    return {"ok": 0, "tight": 1, "critical": 2}.get(level, 0)


def assess(ram: dict, gpu: dict, stage: str, need_ram_gb: float | None = None, need_vram_gb: float | None = None,
           governor_budget_gb: float | None = None, shared_baseline_gb: float | None = None) -> dict:
    """Pure function (CPU-testable). Returns {"level", "reasons", "advice", "physical_budget_gb"}."""
    reasons, advice = [], []
    level = "ok"

    def bump(lv):
        nonlocal level
        if level_rank(lv) > level_rank(level):
            level = lv

    avail = ram.get("ram_avail_gb")
    if avail is not None:
        if need_ram_gb is not None and avail < need_ram_gb:
            bump("critical" if avail < 0.5 * need_ram_gb or avail < 2 else "tight")
            reasons.append(f"{avail:.1f} GB RAM available, {stage} needs about {need_ram_gb:.1f} GB: Windows will "
                           "trim or page memory")
            advice.append("close memory-heavy programs (browser tabs, the Nova text engine) before video runs")
        elif avail < 1.0:
            bump("critical")
            reasons.append(f"only {avail:.2f} GB RAM available")
        elif avail < 2.5:
            bump("tight")
            reasons.append(f"{avail:.1f} GB RAM available")
    commit, limit = ram.get("commit_gb"), ram.get("commit_limit_gb")
    if commit and limit and commit > 0.92 * limit:
        bump("tight")
        reasons.append(f"system commit {commit:.0f} of {limit:.0f} GB")
    phys = physical_budget(gpu)
    if phys is not None and governor_budget_gb is not None and phys < governor_budget_gb - 0.5:
        others = gpu.get("others_gb")
        bump("critical" if need_vram_gb is not None and phys < need_vram_gb else "tight")
        reasons.append(f"other processes hold {others:.1f} GiB VRAM: about {phys:.1f} GiB is physically free for "
                       f"Nova (governor budget {governor_budget_gb:.1f} GiB); the rest would land in shared memory")
        advice.append("close GPU-heavy apps (games, browsers with video, other AI tools, the Nova text engine)")
    elif phys is not None and need_vram_gb is not None and phys < need_vram_gb:
        bump("tight")
        reasons.append(f"{stage} needs ~{need_vram_gb:.1f} GiB VRAM, ~{phys:.1f} GiB physically free")
    shared = gpu.get("own_shared_gb")
    if shared is not None and shared_baseline_gb is not None and shared - shared_baseline_gb > SHARED_SPILL_GB:
        bump("tight")
        reasons.append(f"shared GPU memory grew {shared - shared_baseline_gb:.2f} GiB above this run's baseline "
                       f"({shared:.2f} GiB): VRAM is spilling over PCIe")
    return {"level": level, "reasons": reasons, "advice": sorted(set(advice)), "physical_budget_gb":
            None if phys is None else round(phys, 2)}


def physical_budget(gpu: dict) -> float | None:
    """GiB this process may hold in dedicated VRAM without pushing anything into shared memory."""
    total, others = gpu.get("total_gb"), gpu.get("others_gb")
    if total is None or others is None:
        return None
    return max(total - others - WDDM_RESERVE_GB, 0.0)


def vae_budget(governor_budget_gb: float | None, allocated_gb: float, phys_budget_gb: float | None,
               margin_gb: float = 0.5, floor_gb: float = 1.0) -> float:
    """VRAM a VAE tile plan may use: the governor's room, never more than the physical room (pure)."""
    room = (governor_budget_gb if governor_budget_gb is not None else 4.0) - allocated_gb - margin_gb
    if phys_budget_gb is not None:
        room = min(room, phys_budget_gb - allocated_gb - 0.25)
    return max(room, floor_gb)


def pinned_allowed(ram_avail_gb: float | None, pinned_gb: float, keep_free_gb: float = 2.0) -> bool:
    """Pinned (page-locked) staging only while enough RAM stays pageable for Windows and the expert."""
    if ram_avail_gb is None:
        return True
    return ram_avail_gb - pinned_gb >= keep_free_gb


class MemoryManager:
    def __init__(self, device=None, governor_budget_gb: float | None = None, log=print, tel=None,
                 guard: str = "warn"):
        self.device = device
        self.budget = governor_budget_gb
        self.log = log
        self.tel = tel
        self.guard = guard
        self.shared_baseline = None
        self.history: list[dict] = []
        self._warned: set[str] = set()
        self._smi = {}
        self._smi_t = 0.0
        self._gpm = None

    # ---------------------------------------------------------------- probes
    def ram(self) -> dict:
        try:
            import wan_telemetry as wt

            out = wt.system_memory()
            out.update(wt.process_memory())
            return out
        except Exception:
            return {}

    def _smi_query(self) -> dict:
        if time.time() - self._smi_t < 1.0 and self._smi:
            return self._smi
        try:
            line = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=5,
                                  creationflags=NO_WINDOW).stdout.strip().splitlines()[0]
            used, total = (float(x) for x in line.split(","))
            self._smi = {"smi_used_gb": used / 1024, "smi_total_gb": total / 1024}
        except Exception:
            self._smi = {}
        self._smi_t = time.time()
        return self._smi

    def gpu(self) -> dict:
        out = {}
        smi = self._smi_query()
        try:
            import wan_telemetry as wt

            if self._gpm is None:
                self._gpm = wt.GpuProcessMemory()
            g = self._gpm.sample()
            out["own_dedicated_gb"] = g.get("gpu_dedicated_gb")
            out["own_shared_gb"] = g.get("gpu_shared_gb")
            cm = wt.cuda_memory()
            out.update(alloc_gb=cm.get("alloc_gb"), reserved_gb=cm.get("reserved_gb"),
                       dev_free_gb=cm.get("dev_free_gb"), total_gb=cm.get("dev_total_gb"))
        except Exception:
            pass
        if smi:
            out["total_gb"] = out.get("total_gb") or smi["smi_total_gb"]
            own = out.get("own_dedicated_gb")
            if own is None:
                own = out.get("reserved_gb") or 0.0
            out["others_gb"] = round(max(smi["smi_used_gb"] - own, 0.0), 2)
            out["smi_used_gb"] = round(smi["smi_used_gb"], 2)
        if out.get("alloc_gb") is not None and out.get("reserved_gb") is not None:
            out["reclaimable_gb"] = round(max(out["reserved_gb"] - out["alloc_gb"], 0.0), 3)
        return out

    def physical_budget(self) -> float | None:
        return physical_budget(self.gpu())

    # ---------------------------------------------------------------- actions
    def baseline_shared(self) -> None:
        """Record this run's shared-memory baseline (pinned staging + CUDA host allocations), after the expert
        and its streamer are set up."""
        g = self.gpu()
        if g.get("own_shared_gb") is not None:
            self.shared_baseline = g["own_shared_gb"]

    def trim(self, reason: str = "") -> float:
        """Return the allocator's cached-but-free blocks to the driver (between stages only)."""
        try:
            import torch

            if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
                return 0.0
            before = torch.cuda.memory_reserved()
            gc.collect()
            torch.cuda.empty_cache()
            freed = (before - torch.cuda.memory_reserved()) / GiB
            if freed > 0.05:
                self.history.append({"t": time.time(), "trim_gb": round(freed, 2), "why": reason})
            return freed
        except Exception:
            return 0.0

    def preflight(self, stage: str, need_ram_gb: float | None = None, need_vram_gb: float | None = None,
                  trim: bool = False) -> dict:
        ram, gpu = self.ram(), self.gpu()
        res = assess(ram, gpu, stage, need_ram_gb, need_vram_gb, self.budget, self.shared_baseline)
        if trim and (res["level"] != "ok" or (gpu.get("reclaimable_gb") or 0) > 0.25):
            res["trimmed_gb"] = round(self.trim(f"before {stage}"), 2)
        rec = {"stage": stage, "t": round(time.time(), 1), **res,
               "ram_avail_gb": ram.get("ram_avail_gb"), "others_vram_gb": gpu.get("others_gb"),
               "own_shared_gb": gpu.get("own_shared_gb"), "reclaimable_gb": gpu.get("reclaimable_gb")}
        self.history.append(rec)
        if self.tel is not None:
            try:
                self.tel.pressure = {"level": res["level"], "reasons": res["reasons"][:3], "stage": stage,
                                     "physical_budget_gb": res["physical_budget_gb"]}
            except Exception:
                pass
        for r in res["reasons"]:
            key = r.split(":")[0][:60]
            if key in self._warned:
                continue
            self._warned.add(key)
            msg = f"Memory {res['level']} before {stage}: {r}"
            self.log(("WARNING " if res["level"] != "ok" else "") + msg)
            if self.tel is not None and res["level"] != "ok":
                self.tel.warn(f"{r}")
        if res["level"] == "critical" and self.guard == "abort":
            raise MemoryError(f"memory guard: {stage} aborted ({'; '.join(res['reasons'])}). "
                              f"{'; '.join(res['advice'])}")
        return res

    def report_consumers(self, top: int = 5) -> dict:
        """Biggest RAM users (process names only) and GPU compute apps; logged once per run."""
        out = {"ram": [], "gpu": []}
        try:
            import psutil

            procs = []
            for p in psutil.process_iter(["name", "memory_info"]):
                try:
                    procs.append((p.info["memory_info"].rss, p.info["name"], p.pid))
                except Exception:
                    continue
            procs.sort(reverse=True)
            out["ram"] = [{"name": n, "pid": pid, "rss_gb": round(r / GiB, 2)} for r, n, pid in procs[:top]]
        except Exception:
            pass
        try:
            txt = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                                 creationflags=NO_WINDOW).stdout
            for line in txt.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 3:
                    out["gpu"].append({"pid": parts[0], "name": os.path.basename(parts[1]), "used_mib": parts[2]})
        except Exception:
            pass
        if out["ram"]:
            self.log("Top RAM users: " + ", ".join(f"{x['name']} {x['rss_gb']} GB" for x in out["ram"]))
        if out["gpu"]:
            self.log("GPU compute apps: " + ", ".join(f"{x['name']} ({x['used_mib']} MiB)" for x in out["gpu"]))
        return out

    def summary(self) -> dict:
        worst = max((h.get("level", "ok") for h in self.history if "level" in h), key=level_rank, default="ok")
        return {"worst_level": worst, "shared_baseline_gb": self.shared_baseline, "events": self.history[-20:]}
