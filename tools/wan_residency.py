"""Round V12: adaptive GPU residency for the custom weight streamer.

Facts from the 2026-12-19 runs (832x480x49, custom streamer, 2 slots, 0 resident):
  * 40 blocks x 0.356 GiB (FP8 weights + LightX2V LoRA) = 14.2 GiB streamed per diffusion step;
  * measured peak allocated 3.40 GiB, peak reserved 5.48 GiB, dedicated 5.60 GiB of 8 GiB,
    governor budget 6.44 GiB;
  * detailed profile: mean GPU bubble between blocks 3.4 ms vs 739 ms per block -> at this size the
    stream is hidden behind compute; residency mainly saves PCIe traffic, host memcpy and loader CPU
    time. Its speed effect must be MEASURED (bench preset optimized-custom-resident); it is not assumed.

Planner (analytic, conservative): resident blocks only from VRAM that is left after
  non-block weights + streaming slots + activation peak (wan_vram chunk model or a MEASURED peak from
  history at the same size) + VAE if it stays on the GPU + CUDA/cuBLAS workspace + a WDDM reserve
  (Windows compositor and other processes can grow during the run) + a safety margin,
never more than max_fill of the budget, and never so many that fewer than `slots` blocks stream.

Dynamic rebalance (between steps only): after a step the allocator's measured peak reserved memory
is known; spare = budget - peak_reserved - safety. Promote floor(spare / block) more blocks (at most
`promote_step` at once); demote when the device's free memory (other processes) drops below the
reserve. --resident-blocks 0 / --residency off disables all of it.

Round V17.1 (why every 2026-12-20 run kept 0 resident blocks, from the run logs):
  * the auto controller fed the planner the run's OVERALL peak (5.48 GiB reserved), which is the VAE-encode
    peak (the VAE runs while the high expert's streamer is already on the GPU), not the denoise peak
    (3.42 GiB allocated, from the "Step 4/4 done ... (peak 3.42)" lines) -> "no spare VRAM";
  * the planner then stacked workspace 0.35 + WDDM reserve 0.5 + safety 0.4 + max_fill 0.92 on top of the
    governor's own 0.5 GiB margin (~1.75 GiB of margins on a 6.44 GiB budget);
  * the rebalancer compared max_memory_reserved (5.91 GiB, includes the allocator's cached free blocks left
    by the VAE) with the budget, and read cudaMemGetInfo free (0.41 GiB), which does not count our own
    reclaimable cache -> "unchanged" after every step.
V17.1 fix: plan from the MEASURED denoise peak allocated + a fragmentation allowance + one safety margin,
count reserved-but-free memory as ours, bound everything by the PHYSICAL budget (wan_memory: what other
processes leave), promote only after step 1 (the VAE is parked by then, so the VAE tile budget is not
reduced) and let the low expert start with the high expert's final count. Never under memory pressure.
Whether residency speeds anything up at this size must be MEASURED: the stream is already hidden behind
compute (bubble ~0-3 ms vs ~700 ms per block), so the expected gain is small (PCIe/host copy work only).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

GiB = 2 ** 30


@dataclass
class ResidencyPlan:
    resident: int
    slots: int
    prefetch: int
    block_gb: float
    budget_gb: float
    reserved_gb: float
    spare_gb: float
    reasons: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def plan_residency(budget_gb: float, block_gb: float, n_blocks: int, activation_gb: float,
                   nonblock_gb: float = 0.35, slots: int = 2, vae_gb: float = 0.0, workspace_gb: float = 0.35,
                   wddm_reserve_gb: float = 0.5, safety_gb: float = 0.4, max_fill: float = 0.92,
                   max_resident: int | None = None, triple_buffer: bool = False) -> ResidencyPlan:
    """Pure arithmetic (CPU-testable). All inputs in GiB."""
    reasons = []
    slots = 3 if triple_buffer else max(2, int(slots))
    fixed = nonblock_gb + slots * block_gb + activation_gb + vae_gb + workspace_gb + wddm_reserve_gb + safety_gb
    usable = budget_gb * max_fill
    spare = usable - fixed
    if triple_buffer and spare < 0:
        slots = 2
        fixed -= block_gb
        spare = usable - fixed
        reasons.append("triple buffering dropped: no VRAM for a third slot")
    if block_gb <= 0 or spare <= 0:
        resident = 0
        reasons.append(f"no spare VRAM (fixed {fixed:.2f} GiB vs usable {usable:.2f} GiB)")
    else:
        resident = int(spare // block_gb)
    cap = n_blocks - slots
    if max_resident is not None:
        cap = min(cap, int(max_resident))
    if resident > cap:
        reasons.append(f"capped at {cap}")
        resident = max(cap, 0)
    return ResidencyPlan(resident=resident, slots=slots, prefetch=slots - 1, block_gb=round(block_gb, 4),
                         budget_gb=round(budget_gb, 2), reserved_gb=round(fixed, 2),
                         spare_gb=round(spare - resident * block_gb, 2), reasons=reasons)


def rebalance_target(current: int, n_blocks: int, slots: int, block_gb: float, budget_gb: float,
                     peak_reserved_gb: float, device_free_gb: float | None, safety_gb: float = 0.4,
                     reserve_gb: float = 0.5, promote_step: int = 4, max_resident: int | None = None) -> tuple[int, str]:
    """New resident count after a measured step (pure arithmetic, CPU-testable)."""
    cap = n_blocks - slots if max_resident is None else min(n_blocks - slots, int(max_resident))
    if device_free_gb is not None and device_free_gb < reserve_gb and current > 0:
        drop = min(current, max(1, int((reserve_gb - device_free_gb) // max(block_gb, 1e-6)) + 1))
        return current - drop, f"device free {device_free_gb:.2f} GiB < reserve {reserve_gb} GiB (other processes)"
    spare = budget_gb - peak_reserved_gb - safety_gb
    if spare < 0 and current > 0:
        drop = min(current, int(-spare // max(block_gb, 1e-6)) + 1)
        return current - drop, f"measured peak {peak_reserved_gb:.2f} GiB above budget-safety"
    add = int(spare // block_gb) if block_gb > 0 else 0
    add = min(add, promote_step, max(cap - current, 0))
    if add > 0:
        return current + add, f"measured peak reserved {peak_reserved_gb:.2f} GiB leaves {spare:.2f} GiB spare"
    return current, "unchanged"


FRAG_GB = 0.35      # allocator fragmentation allowance on top of a measured allocated peak
SAFETY_GB = 0.35


def plan_residency_measured(budget_gb: float, block_gb: float, n_blocks: int, denoise_peak_alloc_gb: float,
                            resident_in_peak: int = 0, slots: int = 2, phys_budget_gb: float | None = None,
                            frag_gb: float = FRAG_GB, safety_gb: float = SAFETY_GB,
                            max_resident: int | None = None) -> ResidencyPlan:
    """V17.1: resident blocks from a MEASURED denoise peak (pure arithmetic, CPU-testable).

    The measured peak already contains the non-block weights, the streaming slots, the activations and the
    `resident_in_peak` blocks of that run, so nothing is double counted."""
    reasons = []
    room = budget_gb
    if phys_budget_gb is not None and phys_budget_gb < room:
        room = phys_budget_gb
        reasons.append(f"physical VRAM budget {phys_budget_gb:.2f} GiB < governor budget {budget_gb:.2f} GiB")
    base = denoise_peak_alloc_gb - resident_in_peak * block_gb      # peak with 0 resident
    fixed = base + frag_gb + safety_gb
    spare = room - fixed
    resident = int(spare // block_gb) if block_gb > 0 and spare > 0 else 0
    if resident <= 0:
        reasons.append(f"no spare VRAM (measured denoise peak {denoise_peak_alloc_gb:.2f} GiB + margins "
                       f"{frag_gb + safety_gb:.2f} vs {room:.2f} GiB)")
        resident = 0
    cap = n_blocks - max(2, int(slots))
    if max_resident is not None:
        cap = min(cap, int(max_resident))
    if resident > cap:
        reasons.append(f"capped at {cap}")
        resident = max(cap, 0)
    return ResidencyPlan(resident=resident, slots=max(2, int(slots)), prefetch=max(2, int(slots)) - 1,
                         block_gb=round(block_gb, 4), budget_gb=round(room, 2), reserved_gb=round(fixed, 2),
                         spare_gb=round(spare - resident * block_gb, 2), reasons=reasons)


def rebalance_target_v2(current: int, n_blocks: int, slots: int, block_gb: float, budget_gb: float,
                        peak_alloc_gb: float, reclaimable_gb: float = 0.0, device_free_gb: float | None = None,
                        phys_budget_gb: float | None = None, pressure: str = "ok", frag_gb: float = FRAG_GB,
                        safety_gb: float = SAFETY_GB, reserve_gb: float = 0.5, promote_step: int = 1,
                        max_resident: int | None = None, peak_reserved_gb: float | None = None) -> tuple[int, str]:
    """V17.1 rebalance (pure, CPU-testable): measured peak ALLOCATED, our reclaimable cache counted as ours,
    bounded by the physical budget; demote under pressure, never promote under pressure."""
    cap = n_blocks - slots if max_resident is None else min(n_blocks - slots, int(max_resident))
    eff_free = None if device_free_gb is None else device_free_gb + max(reclaimable_gb, 0.0)
    if eff_free is not None and eff_free < reserve_gb and current > 0:
        drop = min(current, max(1, int((reserve_gb - eff_free) // max(block_gb, 1e-6)) + 1))
        return current - drop, f"device free {eff_free:.2f} GiB (incl. own cache) < reserve {reserve_gb} GiB"
    room = budget_gb if phys_budget_gb is None else min(budget_gb, phys_budget_gb)
    # Observed reserved peak captures workspace/fragmentation omitted by
    # peak allocated alone. A missing reserved peak is unsafe for promotion.
    peak = max(peak_alloc_gb + frag_gb, peak_reserved_gb or 0.0)
    spare = min(room - peak - safety_gb,
                eff_free - reserve_gb if eff_free is not None else 0.0)
    if spare < 0 and current > 0:
        drop = min(current, int(-spare // max(block_gb, 1e-6)) + 1)
        return current - drop, f"measured peak {peak_alloc_gb:.2f} GiB + margins above {room:.2f} GiB"
    if pressure in ("tight", "critical"):
        return 0, f"memory pressure {pressure}: release resident blocks"
    if device_free_gb is None or phys_budget_gb is None or peak_reserved_gb is None:
        return current, "VRAM telemetry incomplete: no promotion"
    add = int(spare // block_gb) if block_gb > 0 else 0
    add = min(add, promote_step, max(cap - current, 0))
    if add > 0:
        return current + add, (f"measured peak allocated {peak_alloc_gb:.2f} GiB leaves {spare:.2f} GiB of "
                               f"{room:.2f} GiB")
    return current, "unchanged"


class Rebalancer:
    """Applies rebalance_target to a live BlockStreamer between steps."""

    def __init__(self, streamer, budget_gb: float, safety_gb: float = 0.4, reserve_gb: float = 0.5,
                 max_resident: int | None = None, log=print, enabled: bool = True, memory=None,
                 mode: str = "v2"):
        self.memory = memory          # wan_memory.MemoryManager (physical budget, pressure) or None
        self.mode = mode              # v2 (V17.1, allocated-based) | v1 (V12, reserved-based)
        self.s = streamer
        self.budget_gb = budget_gb
        self.safety_gb = safety_gb
        self.reserve_gb = reserve_gb
        self.max_resident = max_resident
        self.log = log
        self.enabled = enabled
        self.history = []

    def after_step(self) -> int:
        if not self.enabled or self.s is None:
            return getattr(self.s, "resident", 0)
        import torch

        try:
            free = torch.cuda.mem_get_info()[0] / GiB
        except Exception:
            free = None
        if self.mode == "v2":
            peak = torch.cuda.max_memory_allocated() / GiB
            reclaim = (torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / GiB
            phys, pressure = None, "ok"
            if self.memory is not None:
                try:
                    check = self.memory.preflight("residency rebalance")
                    phys = check.get("physical_budget_gb")
                    pressure = check.get("level", "critical")
                except Exception:
                    phys, pressure = None, "critical"
            reserved_peak = torch.cuda.max_memory_reserved() / GiB
            target, why = rebalance_target_v2(self.s.resident, self.s.n, self.s.slots, self.s.block_bytes / GiB,
                                              self.budget_gb, peak, reclaim, free, phys, pressure,
                                              max_resident=self.max_resident, peak_reserved_gb=reserved_peak)
            self.history.append({"peak_reserved_gb": round(reserved_peak, 2), "peak_alloc_gb": round(peak, 2), "reclaimable_gb": round(reclaim, 2),
                                 "free_gb": free and round(free, 2), "phys_budget_gb": phys and round(phys, 2),
                                 "pressure": pressure, "from": self.s.resident, "to": target, "why": why})
            if target != self.s.resident:
                torch.cuda.empty_cache()          # give the cached VAE leftovers back before growing
                try:
                    self.s.set_resident(target, why)
                except RuntimeError:
                    # Promotion can partially succeed before allocation fails.
                    self.s.set_resident(0, "promotion failed: revert to streaming")
                    torch.cuda.empty_cache()
                    self.enabled = False
            return self.s.resident
        peak = torch.cuda.max_memory_reserved() / GiB
        target, why = rebalance_target(self.s.resident, self.s.n, self.s.slots, self.s.block_bytes / GiB,
                                       self.budget_gb, peak, free, self.safety_gb, self.reserve_gb,
                                       max_resident=self.max_resident)
        self.history.append({"peak_reserved_gb": round(peak, 2), "free_gb": free and round(free, 2),
                             "from": self.s.resident, "to": target, "why": why})
        if target != self.s.resident:
            self.s.set_resident(target, why)
        return self.s.resident
