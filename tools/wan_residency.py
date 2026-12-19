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


class Rebalancer:
    """Applies rebalance_target to a live BlockStreamer between steps."""

    def __init__(self, streamer, budget_gb: float, safety_gb: float = 0.4, reserve_gb: float = 0.5,
                 max_resident: int | None = None, log=print, enabled: bool = True):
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

        peak = torch.cuda.max_memory_reserved() / GiB
        try:
            free = torch.cuda.mem_get_info()[0] / GiB
        except Exception:
            free = None
        target, why = rebalance_target(self.s.resident, self.s.n, self.s.slots, self.s.block_bytes / GiB,
                                       self.budget_gb, peak, free, self.safety_gb, self.reserve_gb,
                                       max_resident=self.max_resident)
        self.history.append({"peak_reserved_gb": round(peak, 2), "free_gb": free and round(free, 2),
                             "from": self.s.resident, "to": target, "why": why})
        if target != self.s.resident:
            self.s.set_resident(target, why)
        return self.s.resident
