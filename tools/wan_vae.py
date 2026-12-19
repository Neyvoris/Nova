"""Round V14: Wan 2.1 VAE (AutoencoderKLWan) tiling, precision, progress and fallbacks.

Measured (2026-12-18/19): VAE encode 93.3 s + decode 152.5 s at full resolution (81 frames);
24.4 s + 43.4 s at 832x480x49. Both are FP32, spatially tiled with diffusers' defaults
(256x256 sample tiles, stride 192 -> 64 px overlap). The I2V pipeline also ENCODES a full-length
conditioning video (first frame + zero frames), so encode is not a single-image cost.

Why tile geometry matters: diffusers walks `range(0, H, stride)`, so a size that is not a multiple of
the stride gets an extra sliver tile, and every tile recomputes its 64 px overlap. At 1280x720 the
default geometry is 4 x 7 = 28 tiles covering ~1.65x the frame area; at 832x480 it is 3 x 5 = 15
tiles covering ~1.66x (sliver rows/columns included). Fewer, larger tiles with the same 64 px
overlap compute less (see tile_plan()). Changing tile geometry changes WHERE seams are blended, so
the output is not bit-identical to the default tiling: "auto" tiling is therefore not part of the
QUALITY profile and needs an SSIM/PSNR check (bench).

Modes (--vae-tiling):
  default        diffusers' 256/192 tiles (unchanged behaviour, QUALITY)
  auto           fewest tiles whose ESTIMATED activation memory fits the free budget, 64 px overlap,
                 no sliver tiles; on CUDA OOM it steps down to smaller tiles and finally to default
  off            no spatial tiling (only if the estimate fits; else behaves like auto)
  <H>x<W>[:<o>]  explicit sample tile size and overlap, e.g. 480x448:64

--vae-dtype fp32 (default, reference path kept) | bf16 | fp16: APPROXIMATE, opt-in. After every
reduced-precision encode/decode the output is checked for NaN/Inf and, if any, recomputed in FP32.

Progress: forward hooks on vae.encoder / vae.decoder count the real per-tile, per-chunk calls
(tiles x temporal chunks), so the UI shows "VAE decode 37/315" with an ETA instead of sitting at 100 %.

The memory model (bytes per sample pixel of a tile) is an ESTIMATE until a real run records
the measured VAE peaks; wan_autotune stores those peaks and uses them when available.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

GiB = 2 ** 30
# ESTIMATE: peak bytes per sample pixel of one tile while decoding one latent frame (4 output frames)
# in FP32. Derived from the decoder's widest full-resolution stage (up to 192 channels x (4+2 cached)
# frames x 4 B, ~3 live tensors) -> ~13.8 KB/px. Encoder (1+4 frames, 96-384 ch, downsampling) ~ 9 KB/px.
DECODE_BYTES_PER_PX = {"fp32": 13_824, "bf16": 6_912, "fp16": 6_912}
ENCODE_BYTES_PER_PX = {"fp32": 9_216, "bf16": 4_608, "fp16": 4_608}
VAE_WEIGHTS = {"fp32": 0.48 * GiB, "bf16": 0.24 * GiB, "fp16": 0.24 * GiB}
DEFAULT_TILE = (256, 256, 192, 192)
SPATIAL = 8                       # Wan 2.1 VAE spatial compression
ALIGN = 32                        # tile/stride alignment in sample pixels (multiple of 8 latent px x 4)


@dataclass
class TilePlan:
    mode: str
    tiling: bool
    tile_h: int
    tile_w: int
    stride_h: int
    stride_w: int
    rows: int
    cols: int
    overlap: int
    area_factor: float            # computed sample pixels / frame pixels (1.0 = no overlap work)
    est_decode_gb: float
    est_encode_gb: float
    notes: str = ""

    @property
    def tiles(self) -> int:
        return self.rows * self.cols

    def as_dict(self) -> dict:
        d = asdict(self)
        d["tiles"] = self.tiles
        return d


def _ceil_to(x: float, m: int) -> int:
    return int(math.ceil(x / m) * m)


def grid(size: int, tile: int, stride: int) -> list[tuple[int, int]]:
    """Exactly diffusers' loop: for i in range(0, size, stride): tile [i, min(i + tile, size))."""
    return [(i, min(i + tile, size)) for i in range(0, size, stride)]


def area_factor(h: int, w: int, th: int, tw: int, sh: int, sw: int) -> float:
    rows, cols = grid(h, th, sh), grid(w, tw, sw)
    hs = sum(b - a for a, b in rows)
    ws = sum(b - a for a, b in cols)
    return hs * ws / float(h * w)


def _plan(mode, h, w, th, tw, sh, sw, overlap, dtype, notes="", tiling=True) -> TilePlan:
    if not tiling or (w <= tw and h <= th):
        rows = cols = 1
        th, tw = h, w
        fac = 1.0
        tiling = False
    else:
        rows, cols = len(grid(h, th, sh)), len(grid(w, tw, sw))
        fac = area_factor(h, w, th, tw, sh, sw)
    px = min(th, h) * min(tw, w)
    return TilePlan(mode, tiling, th, tw, sh, sw, rows, cols, overlap, round(fac, 3),
                    round((px * DECODE_BYTES_PER_PX[dtype] + VAE_WEIGHTS[dtype]) / GiB, 2),
                    round((px * ENCODE_BYTES_PER_PX[dtype] + VAE_WEIGHTS[dtype]) / GiB, 2), notes)


def default_plan(h: int, w: int, dtype: str = "fp32") -> TilePlan:
    th, tw, sh, sw = DEFAULT_TILE
    return _plan("default", h, w, th, tw, sh, sw, th - sh, dtype)


def even_split(size: int, n: int, overlap: int) -> tuple[int, int]:
    """Tile and stride so that range(0, size, stride) yields exactly n tiles (no sliver)."""
    if n <= 1:
        return size, size
    stride = _ceil_to(size / n, ALIGN // 4)          # multiples of 8 sample px (1 latent px)
    stride = max(stride, ALIGN // 4)
    while len(range(0, size, stride)) > n:
        stride += ALIGN // 4
    return stride + overlap, stride


def candidates(h: int, w: int, overlap: int = 64, max_splits: int = 8):
    seen = set()
    for nh in range(1, max_splits + 1):
        for nw in range(1, max_splits + 1):
            th, sh = even_split(h, nh, overlap)
            tw, sw = even_split(w, nw, overlap)
            key = (th, tw, sh, sw)
            if key in seen:
                continue
            seen.add(key)
            yield nh, nw, th, tw, sh, sw


def tile_plan(width: int, height: int, mode: str = "default", budget_gb: float | None = None,
              dtype: str = "fp32", overlap: int = 64, exclude: set | None = None) -> TilePlan:
    """Pure geometry + memory estimate (CPU-testable). budget_gb = VRAM the VAE may use."""
    h, w = int(height), int(width)
    exclude = exclude or set()
    if mode == "default":
        return default_plan(h, w, dtype)
    if mode not in ("auto", "off"):
        size, _, ov = str(mode).partition(":")
        th, _, tw = size.lower().partition("x")
        th, tw = int(th), int(tw or th)
        ov = int(ov) if ov else overlap
        if th <= ov or tw <= ov:
            raise ValueError(f"--vae-tiling {mode}: tile must be larger than the overlap")
        return _plan(mode, h, w, th, tw, th - ov, tw - ov, ov, dtype)
    budget = (budget_gb if budget_gb is not None else 4.0) * GiB
    limit_px = max((budget - VAE_WEIGHTS[dtype]) / DECODE_BYTES_PER_PX[dtype], 0)
    if mode == "off" and h * w <= limit_px and (h, w, h, w) not in exclude:
        return _plan("off", h, w, h, w, h, w, 0, dtype, tiling=False)
    best = None
    for nh, nw, th, tw, sh, sw in candidates(h, w, overlap):
        if (th, tw, sh, sw) in exclude:
            continue
        px = min(th, h) * min(tw, w)
        if px > limit_px:
            continue
        p = _plan("auto", h, w, th, tw, sh, sw, overlap if (nh > 1 or nw > 1) else 0, dtype,
                  tiling=nh > 1 or nw > 1)
        key = (p.area_factor, p.tiles)
        if best is None or key < best[0]:
            best = (key, p)
    if best is None:
        p = default_plan(h, w, dtype)
        p.notes = "auto: no larger tile fits the estimate; using default tiles"
        return p
    p = best[1]
    d = default_plan(h, w, dtype)
    if p.area_factor >= d.area_factor:
        d.notes = "auto: default tiles are already the cheapest that fit"
        return d
    return p


def apply(vae, plan: TilePlan) -> None:
    if plan.tiling:
        vae.enable_tiling(tile_sample_min_height=plan.tile_h, tile_sample_min_width=plan.tile_w,
                          tile_sample_stride_height=plan.stride_h, tile_sample_stride_width=plan.stride_w)
    else:
        vae.use_tiling = False


def calls_for(plan: TilePlan, frames: int, kind: str) -> int:
    """Real number of encoder/decoder forward calls diffusers makes (tiles x temporal chunks)."""
    lat_t = (frames - 1) // 4 + 1
    return plan.tiles * lat_t           # encode: 1 + (F-1)//4 chunks; decode: one call per latent frame


class Progress:
    """Counts vae.encoder / vae.decoder forward calls and reports done/total with an ETA."""

    def __init__(self, vae, report=None, tel=None):
        self.report = report
        self.tel = tel
        self.kind = None
        self.total = 0
        self.done = 0
        self.t0 = None
        self.handles = [vae.encoder.register_forward_hook(self._hook("encode")),
                        vae.decoder.register_forward_hook(self._hook("decode"))]
        self.log = []

    def begin(self, kind: str, total: int) -> None:
        self.kind, self.total, self.done, self.t0 = kind, max(int(total), 1), 0, time.perf_counter()

    def _hook(self, kind):
        def post(module, args, out):
            if self.kind != kind:
                return None
            self.done += 1
            el = time.perf_counter() - self.t0
            eta = el / self.done * max(self.total - self.done, 0)
            if self.tel is not None:
                self.tel.progress(detail=f"VAE {kind} {self.done}/{self.total}", vae_done=self.done,
                                  vae_total=self.total, vae_eta_s=round(eta, 1))
            if self.report is not None:
                self.report(kind, self.done, self.total, eta)
            return None
        return post

    def end(self) -> dict:
        rec = {"kind": self.kind, "calls": self.done, "expected": self.total,
               "seconds": round(time.perf_counter() - self.t0, 2) if self.t0 else None}
        self.log.append(rec)
        self.kind = None
        return rec

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def finite(t) -> bool:
    import torch

    return bool(torch.isfinite(t).all().item())


def run_adaptive(vae, fn, width: int, height: int, frames: int, kind: str, mode: str, budget_gb: float,
                 dtype: str = "fp32", progress: Progress | None = None, log=print, first_plan: TilePlan | None = None):
    """Run fn() (an encode or decode) with the tile plan; on CUDA OOM retry with smaller tiles, then
    with the default tiles. Reduced precision outputs with NaN/Inf are recomputed in FP32.
    Returns (result, record)."""
    import torch

    rec = {"kind": kind, "mode": mode, "dtype": dtype, "attempts": []}
    tried = set()
    plan = first_plan or tile_plan(width, height, mode, budget_gb, dtype)
    while True:
        apply(vae, plan)
        tried.add((plan.tile_h, plan.tile_w, plan.stride_h, plan.stride_w))
        if progress is not None:
            progress.begin(kind, calls_for(plan, frames, kind))
        t0 = time.perf_counter()
        try:
            out = fn()
            att = {"plan": plan.as_dict(), "ok": True, "s": round(time.perf_counter() - t0, 2)}
            if progress is not None:
                att["progress"] = progress.end()
            rec["attempts"].append(att)
            break
        except torch.OutOfMemoryError as error:
            if progress is not None:
                progress.end()
            rec["attempts"].append({"plan": plan.as_dict(), "ok": False, "error": "OOM"})
            vae.clear_cache()
            torch.cuda.empty_cache()
            if plan.mode == "default":
                raise
            nxt = tile_plan(width, height, "auto", budget_gb * 0.7, dtype, exclude=tried)
            if (nxt.tile_h, nxt.tile_w, nxt.stride_h, nxt.stride_w) in tried:
                nxt = default_plan(height, width, dtype)
            log(f"VAE {kind}: CUDA OOM with {plan.tile_h}x{plan.tile_w} tiles ({error.__class__.__name__}); "
                f"retrying with {nxt.tile_h}x{nxt.tile_w} ({nxt.mode})")
            plan = nxt
    rec["plan"] = plan.as_dict()
    return out, rec


def set_dtype(vae, dtype: str, channels_last: bool = False):
    import torch

    dt = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
    vae.to(dtype=dt)
    if channels_last:
        try:
            vae.to(memory_format=torch.channels_last_3d)
        except Exception:
            pass
    return dt
