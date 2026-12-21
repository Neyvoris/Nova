"""Round V19.5: quality-recovery helpers for the Wan video engine (no model, no GPU work at import time).

  fit_image      EXIF orientation, transparency and framing (crop | aspect | pad)
  distill_sigmas the LightX2V 4-step training timesteps (1000, 750, 500, 250; shift 5) as an alternative to
                 the 'beta' schedule of the checkpoint author's ComfyUI workflow
  DenoiseGuard   exact-math memory protection while the experts run:
                   * the allocator may not grow far beyond what the step really needs. In the V19.4 65-frame run
                     reserved memory grew from 4.06 to 6.39 GiB in step 2 while the allocated peak stayed at
                     4.12 GiB, shared GPU memory grew with it and two steps took 626 s / 1373 s instead of 230 s;
                   * a CUDA OOM repeats the SAME step with half the query chunk (same tensors, same maths);
                   * when Windows runs out of free RAM, clean file-backed pages of the expert are handed back.
Resolution, frames, steps and precision are never changed here.
"""
from __future__ import annotations

import time

GiB = 2 ** 30
MIN_CHUNK = 1024


# ------------------------------------------------------------------ image
def aspect_size(src_w: int, src_h: int, width: int, height: int, multiple: int = 16) -> tuple[int, int]:
    """Largest multiple-of-16 size with the source proportions and at most width*height pixels (like the
    official Wan I2V code, which derives the size from the picture and an area budget)."""
    area, ratio = width * height, src_w / src_h
    h0 = (area / ratio) ** 0.5
    best = None
    for h in range(multiple, int(h0) + 4 * multiple, multiple):
        w = max(multiple, round(h * ratio / multiple) * multiple)
        if w * h > area:
            continue
        err = abs(w / h / ratio - 1)
        score = w * h / area - 4 * err           # use the area, but do not stretch
        if best is None or score > best[0]:
            best = (score, w, h)
    return best[1], best[2]


def open_rgb(image):
    """Apply the camera orientation; put transparent pictures on white (not on whatever colour is hidden)."""
    from PIL import Image, ImageOps

    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        base = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(base, rgba)
    return image.convert("RGB")


def fit_image(image, width: int, height: int, mode: str = "crop"):
    """Returns (image, width, height, note). aspect keeps the whole picture and changes the video size inside
    the same pixel budget; pad keeps the size and adds borders; crop is the pre-V19.5 centre crop."""
    from PIL import Image, ImageOps

    image = open_rgb(image)
    sw, sh = image.size
    note = ""
    if mode == "aspect":
        w, h = aspect_size(sw, sh, width, height)
        if (w, h) != (width, height):
            note = f"video size {w}x{h} instead of {width}x{height} to keep the picture's proportions"
        width, height = w, h
    kept = min(1.0, (width / height) / (sw / sh), (sw / sh) / (width / height))
    if mode == "pad" and kept < 0.999:
        out = ImageOps.pad(image, (width, height), method=Image.Resampling.LANCZOS, color=(0, 0, 0))
        return out, width, height, "borders added to keep the whole picture"
    if mode == "crop" and kept < 0.98:
        note = f"centre crop removes {100 * (1 - kept):.0f} % of the picture (--image-fit aspect keeps it)"
    if sw * sh < 0.5 * width * height:
        note += (("; " if note else "") + f"the picture has only {sw}x{sh} pixels: small faces and lettering start "
                 "blurred, a larger original helps more than any engine setting")
    return ImageOps.fit(image, (width, height), method=Image.Resampling.LANCZOS), width, height, note


# --------------------------------------------------------------- schedule
def distill_sigmas(steps: int, shift: float) -> list[float]:
    return [shift * s / (1 + (shift - 1) * s) for s in (1 - i / steps for i in range(steps))]


# ----------------------------------------------------------------- memory
def release_file_pages() -> bool:
    """Ask Windows to move this process' pages out of its working set. The expert weights are clean pages of the
    checkpoint file: they stay in the standby list and return with a soft fault while RAM suffices."""
    import os

    if os.name != "nt":
        return False
    import ctypes

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.K32EmptyWorkingSet.argtypes = [ctypes.c_void_p]
    return bool(k.K32EmptyWorkingSet(k.GetCurrentProcess()))


class DenoiseGuard:
    def __init__(self, governor, budget_gb: float, estimate, cfg, device, physical=None, log=print,
                 fallbacks: list | None = None, headroom_gb: float = 0.9, low_ram_gb: float = 1.5):
        self.gov, self.budget, self.estimate, self.cfg = governor, budget_gb, estimate, cfg
        self.device, self.physical, self.log = device, physical, log
        self.fallbacks = fallbacks if fallbacks is not None else []
        self.headroom, self.low_ram = headroom_gb, low_ram_gb
        self.limit = None
        self.stats = {"limits_gb": [], "cache_released_gb": 0.0, "oom_retries": 0, "ram_releases": 0}
        self._ram_t = self._check_t = 0.0
        self._floor = 0.0

    def target(self, phys: float | None) -> float:
        """Allocator limit for the next step (pure): the estimated need plus headroom, never above the budget."""
        need = max(self.estimate(self.cfg.chunk) + self.headroom, self._floor)
        limit = min(self.budget, need)
        if phys is not None and phys < limit:
            limit = max(phys, min(self.estimate(self.cfg.chunk) + 0.3, self.budget))
        return round(limit, 3)

    def _apply(self, limit: float) -> None:
        import torch

        self.limit = limit
        if self.gov is not None and self.gov.hard_cap and self.gov.total_gb:
            idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
            torch.cuda.set_per_process_memory_fraction(max(min(limit / self.gov.total_gb, 1.0), 0.05), idx)

    def before_step(self) -> None:
        """Between steps nothing is computing: give unused cache back, then set the limit for this step."""
        import torch

        before = torch.cuda.memory_reserved(self.device)
        torch.cuda.empty_cache()
        self.stats["cache_released_gb"] = round(
            self.stats["cache_released_gb"] + (before - torch.cuda.memory_reserved(self.device)) / GiB, 2)
        phys = None
        if self.physical is not None:
            try:
                phys = self.physical()
            except Exception:
                phys = None
        limit = self.target(phys)
        self._apply(limit)
        self.stats["limits_gb"].append(limit)

    def restore(self) -> None:
        """Denoising is over: the VAE gets the whole budget again."""
        self._apply(self.budget)

    def on_block(self) -> None:
        now = time.monotonic()
        if now - self._check_t < 1.0:
            return
        self._check_t = now
        import psutil

        if psutil.virtual_memory().available / GiB < self.low_ram and now - self._ram_t > 30:
            self._ram_t = now
            if release_file_pages():
                self.stats["ram_releases"] += 1
                if self.stats["ram_releases"] == 1:
                    self.log(f"Less than {self.low_ram} GB RAM free: expert file pages handed back to Windows")

    def wrap(self, model) -> None:
        """Repeat a transformer pass that ran out of VRAM. The model input is not modified by a pass (only the
        embedded copy is), chunking is exact, so the repeated step is the same step."""
        import torch

        inner = model.forward

        def guarded(*a, **k):
            while True:
                try:
                    return inner(*a, **k)
                except torch.OutOfMemoryError as error:
                    chunk = self.cfg.chunk
                    full = self.limit is not None and self.limit >= self.budget - 0.01
                    if full and (not chunk or chunk <= MIN_CHUNK):
                        raise
                    why = str(error)[:160]
                self._recover(model, full, why)

        model.forward = guarded

    def _recover(self, model, full: bool, why: str) -> None:
        import gc
        import torch

        old = self.cfg.chunk
        if old and old > MIN_CHUNK:
            self.cfg.chunk = max(MIN_CHUNK, old // 2)
        streamer = getattr(model, "_nova_streamer", None)
        if streamer is not None:
            streamer.reset_after_abort()
        gc.collect()
        torch.cuda.empty_cache()
        self._floor = self.budget
        self._apply(self.budget)
        self.stats["oom_retries"] += 1
        self.fallbacks.append({"what": "query_chunk", "from": old, "to": self.cfg.chunk, "why": why})
        self.log(f"VRAM ran out inside a step: repeating the same step with chunk {self.cfg.chunk} (was {old}); "
                 "resolution, frames and precision unchanged")
