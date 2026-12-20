"""Round V19.1: persistent cache of the VAE conditioning latents (Wan 2.2 I2V).

Wan I2V encodes a full-length conditioning video (the first frame + zero frames) with the VAE before step 1.
For a repeated generation with the same image, size and frame count (new prompt or seed) that encode is
identical work: 16.8-18.3 s at 832x480x49 (MEASURED, 2026-12-20). This cache stores the encoder output
(the DiagonalGaussian parameters, ~6 MB at 720x320x49) and returns it instead of running the encoder.

Key (blake2b) = the exact input tensor the pipeline passes to vae.encode (bytes, dtype, shape: this covers
image content, resolution, frame count, resize/crop and diffusers' own preprocessing) + VAE identity (weights
file size and mtime, config) + VAE dtype + tile plan (tile geometry changes the numbers) + diffusers version +
cache format version. Only results computed with the requested plan and without OOM fallback or FP32 retry are
stored, so a hit is bit-identical to recomputing.

Storage: outputs/wan/condcache/<key>.pt + <key>.json; bounded (entries and bytes, least recently used out);
atomic writes (temp file + os.replace); a file that fails to load or whose stored digest does not match is
deleted and treated as a miss. Never raises into the job: any error = miss.

Rejected (measured, not worth caching): the preprocessed source image. image_preprocess 0.044 s and
image_to_tensor 0.014 s in the 2026-12-20 02:06 run; hashing the result would cost about as much.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

FORMAT = 1
NOVA = Path(__file__).resolve().parents[1]
DEFAULT_DIR = NOVA / "outputs" / "wan" / "condcache"


def tensor_digest(t) -> str:
    """blake2b over dtype, shape and raw bytes (CPU copy; ~0.1-0.3 s for 100-300 MB)."""
    import torch

    h = hashlib.blake2b(digest_size=20)
    h.update(str(t.dtype).encode())
    h.update(str(tuple(t.shape)).encode())
    x = t.detach()
    if x.device.type != "cpu":
        x = x.to("cpu")
    x = x.contiguous()
    if x.dtype == torch.bfloat16:
        x = x.view(torch.int16)
    h.update(x.numpy().tobytes())
    return h.hexdigest()


def vae_identity(support: Path | str) -> str:
    p = Path(support) / "vae"
    parts = []
    for name in ("config.json", "diffusion_pytorch_model.safetensors"):
        f = p / name
        try:
            st = f.stat()
            parts.append(f"{name}:{st.st_size}:{int(st.st_mtime)}")
        except OSError:
            parts.append(f"{name}:missing")
    return "|".join(parts)


def make_key(input_digest: str, vae_id: str, dtype: str, plan: dict | None, extra: str = "") -> str:
    try:
        import diffusers

        dv = getattr(diffusers, "__version__", "?")
    except Exception:
        dv = "?"
    geom = ""
    if plan:
        geom = ",".join(str(plan.get(k)) for k in ("tiling", "tile_h", "tile_w", "stride_h", "stride_w"))
    raw = f"v{FORMAT}|{input_digest}|{vae_id}|{dtype}|{geom}|diffusers={dv}|{extra}"
    return hashlib.blake2b(raw.encode(), digest_size=20).hexdigest()


class CondCache:
    def __init__(self, directory: Path | str | None = None, max_entries: int = 32, max_bytes: int = 2 * 2**30,
                 enabled: bool = True, log=print):
        self.dir = Path(directory or DEFAULT_DIR)
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.enabled = enabled
        self.log = log
        self.stats = {"hits": 0, "misses": 0, "stores": 0, "corrupt": 0, "saved_s": 0.0, "hash_s": 0.0}

    def _paths(self, key: str):
        return self.dir / f"{key}.pt", self.dir / f"{key}.json"

    def get(self, key: str):
        """Returns (tensor on CPU, meta) or None."""
        if not self.enabled:
            return None
        pt, js = self._paths(key)
        if not pt.is_file() or not js.is_file():
            self.stats["misses"] += 1
            return None
        try:
            import torch

            meta = json.loads(js.read_text(encoding="utf-8"))
            t = torch.load(pt, map_location="cpu", weights_only=True)
            if not hasattr(t, "shape") or meta.get("format") != FORMAT or meta.get("digest") != tensor_digest(t):
                raise ValueError("digest mismatch")
            now = time.time()
            os.utime(pt, (now, now))
            self.stats["hits"] += 1
            self.stats["saved_s"] += float(meta.get("encode_s") or 0.0)
            return t, meta
        except Exception as error:
            self.stats["corrupt"] += 1
            self.stats["misses"] += 1
            self.log(f"Conditioning cache entry {key[:12]} unreadable ({type(error).__name__}); recomputing")
            self.drop(key)
            return None

    def put(self, key: str, tensor, meta: dict) -> bool:
        if not self.enabled:
            return False
        try:
            import torch

            self.dir.mkdir(parents=True, exist_ok=True)
            t = tensor.detach().to("cpu").contiguous()
            pt, js = self._paths(key)
            tmp = pt.with_name(f".{pt.name}.{os.getpid()}.tmp")
            torch.save(t, tmp)
            os.replace(tmp, pt)
            meta = dict(meta, format=FORMAT, digest=tensor_digest(t), created=time.time(), shape=list(t.shape),
                        dtype=str(t.dtype))
            tmpj = js.with_name(f".{js.name}.{os.getpid()}.tmp")
            tmpj.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            os.replace(tmpj, js)
            self.stats["stores"] += 1
            self.prune()
            return True
        except Exception as error:
            self.log(f"Conditioning cache store skipped ({type(error).__name__}: {error})")
            return False

    def drop(self, key: str) -> None:
        for p in self._paths(key):
            try:
                p.unlink()
            except OSError:
                pass

    def prune(self) -> int:
        files = sorted(self.dir.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        total, n = 0, 0
        for i, p in enumerate(files):
            size = p.stat().st_size
            if i >= self.max_entries or total + size > self.max_bytes:
                self.drop(p.stem)
                n += 1
            else:
                total += size
        for tmp in self.dir.glob(".*.tmp"):
            try:
                if time.time() - tmp.stat().st_mtime > 3600:
                    tmp.unlink()
            except OSError:
                pass
        return n
