"""Round V2: VRAM model and governor for Wan 2.2 A14B on an 8 GB card.

Why this exists (incident 1218-102400-e7f3, 1280x720x81):
  * umT5-XXL "block streaming" never streamed: diffusers' block-level group offloading only
    groups ModuleList children of the module it is given. UMT5EncoderModel's children are
    `shared` (Embedding) and `encoder` (UMT5Stack), so the whole 10.6 GiB encoder became one
    "unmatched" group and was copied to the GPU at once -> peak 10.71 GiB on an 8 GiB card.
  * In the transformer, the stock WanTransformerBlock materialises full-sequence FP32 copies
    for every norm/modulation/residual, FP64 RoPE products and LoRA/FFN intermediates. At
    720p/81 (75,600 tokens) that is ~24 bytes x tokens x 5120 = ~8.7 GiB of activations.
  * On Windows the NVIDIA driver's default "sysmem fallback" lets such allocations succeed in
    shared system memory. Kernels then read VRAM-spilled tensors over PCIe 4.0 x8: the job
    crawls (no step finished in 40 min) instead of failing with an OOM.

The governor
  1. measures free device memory (torch.cuda.mem_get_info) after the CUDA context exists,
  2. sets budget = min(configured cap, free - margin),
  3. installs a HARD cap: torch.cuda.set_per_process_memory_fraction(budget / total), so the
     caching allocator raises OutOfMemoryError instead of ever asking the driver for memory that
     would land in shared memory,
  4. picks the largest sequence chunk whose estimated peak fits the budget, or refuses the job
     with the numbers (it never lowers resolution/frames by itself).

All estimates here are ANALYTIC (not measured); the profiler records the measured peaks.
"""
from __future__ import annotations

from dataclasses import dataclass, field

GiB = 2 ** 30
DIM = 5120
FFN = 13824
BLOCK_BYTES_FP8 = 14548610448 / 40      # file size / blocks (upper bound incl. non-block tensors)
LORA_BLOCK_BYTES = 1245752600 / 40
NONBLOCK_RESIDENT = 0.35 * GiB          # condition embedder, patch embedding, proj_out, rope buffers
T5_BLOCK_BYTES = 193_000_000 * 2        # umT5-XXL layer, BF16
T5_EMBED_BYTES = 256384 * 4096 * 2      # shared embedding (kept on CPU by the streamed path)
VAE_BYTES_FP32 = 127_000_000 * 4


def latent_tokens(width: int, height: int, frames: int) -> int:
    """Sequence length the Wan transformer sees: latent frames x (H/16) x (W/16)."""
    lat_t = (frames - 1) // 4 + 1
    return lat_t * (height // 16) * (width // 16)


def block_activation_bytes(tokens: int, chunk: int | None, inplace: bool = True) -> int:
    """Peak activation bytes inside one transformer block.

    chunk=None models the stock diffusers block (whole sequence at once, ~24 B x L x D).
    With chunking the full-sequence residents are hidden (2LD) + self-attn K,V (4LD)
    [+ separate output 2LD when not in place]; everything else lives per chunk (~24 B x c x D).
    """
    if chunk is None:
        return 24 * tokens * DIM
    resident = (6 if inplace else 8) * tokens * DIM
    return resident + 24 * min(chunk, tokens) * DIM


@dataclass
class Plan:
    width: int
    height: int
    frames: int
    tokens: int
    budget_gb: float
    chunk: int | None
    est_peak_gb: float
    baseline_peak_gb: float
    fits: bool
    weights_gb: float
    notes: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("width", "height", "frames", "tokens", "budget_gb", "chunk",
                                               "est_peak_gb", "baseline_peak_gb", "fits", "weights_gb", "notes")}


def transformer_weights_bytes(stream_slots: int = 2, resident_blocks: int = 0) -> int:
    dequant_tmp = FFN * DIM * 2                       # largest BF16 dequantised weight
    return int(NONBLOCK_RESIDENT + (stream_slots + resident_blocks) * (BLOCK_BYTES_FP8 + LORA_BLOCK_BYTES)
               + dequant_tmp)


def plan(width: int, height: int, frames: int, budget_gb: float, chunk: int | str | None = "auto",
         inplace: bool = True, stream_slots: int = 2, resident_blocks: int = 0,
         candidates=(16384, 12288, 8192, 6144, 4096, 3072, 2048, 1024)) -> Plan:
    tokens = latent_tokens(width, height, frames)
    weights = transformer_weights_bytes(stream_slots, resident_blocks)
    small = 0.25 * GiB                                 # latents, embeddings, rope tables, cuBLAS workspace
    baseline = (weights + small + block_activation_bytes(tokens, None)) / GiB
    budget = budget_gb * GiB
    notes = []
    if chunk in (None, "off", 0):
        chosen = None
        peak = baseline
    elif chunk == "auto":
        chosen = None
        for c in candidates:
            if weights + small + block_activation_bytes(tokens, c, inplace) <= budget:
                chosen = c
                break
        if chosen is None:
            chosen = candidates[-1]
            notes.append("even the smallest chunk does not fit the budget")
        peak = (weights + small + block_activation_bytes(tokens, chosen, inplace)) / GiB
    else:
        chosen = int(chunk)
        peak = (weights + small + block_activation_bytes(tokens, chosen, inplace)) / GiB
    fits = peak * GiB <= budget
    if baseline * GiB > budget:
        notes.append(f"the stock diffusers block would need ~{baseline:.1f} GiB here (> budget {budget_gb:.2f} GiB)")
    return Plan(width, height, frames, tokens, round(budget_gb, 2), chosen, round(peak, 2), round(baseline, 2),
                fits, round(weights / GiB, 2), notes)


class InsufficientVram(RuntimeError):
    pass


class VramGovernor:
    """Budget + hard cap for one worker process. Call setup() once CUDA is initialised."""

    def __init__(self, cap_gb: float = 7.0, margin_gb: float = 0.5, min_budget_gb: float = 3.0,
                 hard_cap: bool = True, log=print):
        self.cap_gb = cap_gb
        self.margin_gb = margin_gb
        self.min_budget_gb = min_budget_gb
        self.hard_cap = hard_cap
        self.log = log
        self.budget_gb = None
        self.total_gb = None
        self.free_gb = None

    def setup(self, device=None) -> float:
        import torch

        if not torch.cuda.is_available():
            self.budget_gb = self.cap_gb
            return self.budget_gb
        torch.cuda.init()
        dev = torch.device(device) if device is not None else torch.device("cuda")
        device = dev.index if dev.index is not None else torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(device)
        self.free_gb, self.total_gb = free / GiB, total / GiB
        budget = min(self.cap_gb, self.free_gb - self.margin_gb)
        if budget < self.min_budget_gb:
            raise InsufficientVram(
                f"only {self.free_gb:.2f} GiB of {self.total_gb:.2f} GiB VRAM is free (other apps hold the rest); "
                f"the video engine needs at least {self.min_budget_gb + self.margin_gb:.1f} GiB. Close GPU-heavy apps "
                "(browsers with video, 3D apps, games) or the text engine and retry.")
        self.budget_gb = budget
        if self.hard_cap:
            frac = max(min(budget / self.total_gb, 1.0), 0.05)
            torch.cuda.set_per_process_memory_fraction(frac, device)
            self.log(f"VRAM governor: {self.free_gb:.2f} GiB free of {self.total_gb:.2f}; budget {budget:.2f} GiB "
                     f"(hard cap, fraction {frac:.3f}); allocations beyond it raise OOM instead of spilling into "
                     "shared GPU memory")
        else:
            self.log(f"VRAM governor: budget {budget:.2f} GiB (soft, no hard cap)")
        return budget

    def tighten(self, physical_gb: float, floor_gb: float = 3.5, device=None) -> float:
        """V19.1: lower the hard cap to what is PHYSICALLY free (total - other processes - reserve, from
        wan_memory). cudaMemGetInfo under WDDM reports the budget WDDM is willing to give, not free VRAM: on
        2026-12-20 02:06 it said 6.94 GiB free while other apps held 1.8 GiB, the cap became 6.44 GiB, the
        caching allocator grew to 5.99 GiB reserved for 3.42 GiB allocated and the process spilled 1.83 GiB into
        shared memory. Under a cap at the physical limit the allocator frees cached blocks and retries
        instead of growing into shared memory. Below floor_gb the cap is kept (a warning is all we can do)."""
        import torch

        if self.budget_gb is None or physical_gb >= self.budget_gb:
            return self.budget_gb
        if physical_gb < floor_gb:
            # a cap this low would turn the run into a certain OOM; keep the cap, the memory manager warns
            self.log(f"VRAM governor: only {physical_gb:.2f} GiB physically free (< {floor_gb} GiB floor); cap kept "
                     f"at {self.budget_gb:.2f} GiB, shared-memory spill is likely: close GPU-heavy apps")
            return self.budget_gb
        new = physical_gb
        self.budget_gb = new
        if self.hard_cap and torch.cuda.is_available() and self.total_gb:
            dev = torch.device(device) if device is not None else torch.device("cuda")
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            torch.cuda.set_per_process_memory_fraction(max(min(new / self.total_gb, 1.0), 0.05), idx)
        self.log(f"VRAM governor: hard cap lowered to {new:.2f} GiB (physically free VRAM {physical_gb:.2f} GiB: "
                 "other processes hold the rest)")
        return new

    def require(self, p: Plan) -> None:
        if not p.fits:
            raise InsufficientVram(
                f"{p.width}x{p.height}x{p.frames} ({p.tokens} tokens) needs ~{p.est_peak_gb} GiB with chunk {p.chunk}, "
                f"budget is {p.budget_gb} GiB. Choose a lower resolution or fewer frames explicitly; "
                "Nova does not reduce them silently.")
