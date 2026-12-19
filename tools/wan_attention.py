"""Round V4: explicit attention backend selection for the Wan transformer.

Facts checked on this machine (torch 2.11.0+cu128, Windows, RTX 4060 SM 8.9), with tiny tensors:
  * FlashAttention (SDPA FLASH_ATTENTION): NOT compiled into the Windows wheel
    (torch.backends.cuda.is_flash_attention_available() == False).
  * Memory-efficient SDPA (CUTLASS): available, BF16, head_dim 128, also with the permuted
    [B,L,H,D] -> [B,H,L,D] layout diffusers passes. This is what the stock pipeline gets.
  * cuDNN SDPA: available.
  * MATH SDPA: available, but materialises the full attention matrix
    (75,600^2 x 40 heads x 2 B = 457 GB at 720p/81) - never acceptable for real runs.
  * flash-attn 2 / xFormers / SageAttention packages: NOT installed. comfy_kitchen 0.2.44 ships a
    compiled INT8 attention kernel (block-Hadamard rotated INT8 Q/K, FP32 softmax) that reports
    available on SM 8.9; it is approximate and therefore opt-in only.

Modes (--attention):
  auto       best exact fused kernel: flash if compiled, else memory-efficient. MATH is excluded.
  sdpa       PyTorch's own choice among the fused kernels (flash/efficient/cuDNN), MATH excluded.
  flash      FlashAttention only (fails with a clear message where it is not compiled).
  efficient  memory-efficient only.
  cudnn      cuDNN only (exact; speed not yet benchmarked here).
  sage       comfy_kitchen INT8 attention. APPROXIMATE: needs --allow-approximate and passes a
             numerical self-check against the exact kernel before use.
  reference  MATH (exact reference, small tensors / tests only; refuses large inputs).

Every call takes q [B, Lq, H, D] and k, v [B, Lk, H, D] (the diffusers layout) and returns
[B, Lq, H, D].
"""
from __future__ import annotations

import math

MODES = ("auto", "sdpa", "flash", "efficient", "cudnn", "sage", "reference")
REFERENCE_LIMIT_BYTES = 1 << 30


class AttentionUnavailable(RuntimeError):
    pass


def probe(device=None) -> dict:
    """Which kernels run here (tiny tensors, < 1 MB)."""
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    out = {"flash_compiled": bool(torch.backends.cuda.is_flash_attention_available())}
    if not torch.cuda.is_available():
        return out
    q = torch.randn(1, 2, 64, 128, device=device or "cuda", dtype=torch.bfloat16)
    for name, be in (("flash", SDPBackend.FLASH_ATTENTION), ("efficient", SDPBackend.EFFICIENT_ATTENTION),
                     ("cudnn", SDPBackend.CUDNN_ATTENTION), ("math", SDPBackend.MATH)):
        try:
            with sdpa_kernel([be]):
                F.scaled_dot_product_attention(q, q, q)
            out[name] = True
        except Exception:
            out[name] = False
    try:
        import comfy_kitchen as ck

        out["sage_int8"] = bool(ck.int8_attention_is_available(q.device))
    except Exception:
        out["sage_int8"] = False
    try:
        out["auto_choice"] = _fused_choice(q, q, q)
    except Exception:
        pass
    return out


def _fused_choice(q, k, v) -> str:
    import torch

    names = {0: "math", 1: "flash", 2: "efficient", 3: "cudnn", 4: "overrideable"}
    return names.get(int(torch._fused_sdp_choice(q, k, v)), "unknown")


class Attention:
    """fallback=True (Round V11 default): a backend that is unavailable at setup, or that refuses a
    shape at run time, is replaced by memory-efficient SDPA (exact) and the reason is counted in
    self.stats instead of failing the job. fallback=False restores the strict Round V4 behaviour."""

    def __init__(self, mode: str = "auto", allow_approximate: bool = False, log=print, fallback: bool = True):
        if mode not in MODES:
            raise ValueError(f"--attention must be one of {MODES}")
        self.mode = mode
        self.requested = mode
        self.allow_approximate = allow_approximate
        self.log = log
        self.fallback = fallback
        self.backends = None
        self.resolved = None
        self.caps = {}
        self.reported = False
        self.stats = {"calls": 0, "fallback_calls": 0, "reasons": {}, "setup_fallback": None}

    def _note(self, reason: str) -> None:
        r = self.stats["reasons"]
        r[reason] = r.get(reason, 0) + 1

    def setup(self, device=None) -> str:
        try:
            return self._setup(device)
        except AttentionUnavailable as error:
            if not self.fallback or self.mode in ("auto", "efficient", "reference"):
                raise
            self.stats["setup_fallback"] = f"{self.mode}: {error}"
            self.log(f"Attention fallback: {error}; using memory-efficient SDPA (exact) instead")
            self.mode = "efficient"
            return self._setup(device)

    def _setup(self, device=None) -> str:
        import torch
        from torch.nn.attention import SDPBackend

        self.caps = probe(device)
        be = SDPBackend
        if self.mode == "auto":
            if self.caps.get("flash"):
                self.backends, self.resolved = [be.FLASH_ATTENTION, be.EFFICIENT_ATTENTION], "flash"
            elif self.caps.get("efficient"):
                self.backends, self.resolved = [be.EFFICIENT_ATTENTION], "efficient"
            elif self.caps.get("cudnn"):
                self.backends, self.resolved = [be.CUDNN_ATTENTION], "cudnn"
            else:
                raise AttentionUnavailable("no fused attention kernel (flash/efficient/cuDNN) works on this GPU; "
                                           "refusing to fall back to MATH, which materialises the attention matrix")
        elif self.mode == "sdpa":
            self.backends = [be.FLASH_ATTENTION, be.EFFICIENT_ATTENTION, be.CUDNN_ATTENTION]
            self.resolved = "sdpa(no-math)"
        elif self.mode in ("flash", "efficient", "cudnn"):
            if not self.caps.get(self.mode):
                why = " (this PyTorch build was compiled without FlashAttention)" if self.mode == "flash" and \
                    not self.caps.get("flash_compiled") else ""
                raise AttentionUnavailable(f"--attention {self.mode} is not available here{why}")
            self.backends = [{"flash": be.FLASH_ATTENTION, "efficient": be.EFFICIENT_ATTENTION,
                              "cudnn": be.CUDNN_ATTENTION}[self.mode]]
            self.resolved = self.mode
        elif self.mode == "reference":
            self.backends, self.resolved = [be.MATH], "reference(math)"
        elif self.mode == "sage":
            if not self.allow_approximate:
                raise AttentionUnavailable("--attention sage is approximate (INT8); add --allow-approximate to use it")
            if not self.caps.get("sage_int8"):
                raise AttentionUnavailable("comfy_kitchen INT8 attention is not available on this GPU/build")
            self._validate_sage(device)
            self.backends, self.resolved = [be.EFFICIENT_ATTENTION], "sage-int8(approx)"
        self.log(f"Attention: mode {self.mode} -> {self.resolved}; caps {self.caps}")
        return self.resolved

    def _validate_sage(self, device=None, min_cos: float = 0.995) -> None:
        import torch
        import torch.nn.functional as F
        import comfy_kitchen as ck

        g = torch.Generator(device=device or "cuda").manual_seed(0)
        q, k, v = (torch.randn(1, 4, 1024, 128, device=device or "cuda", dtype=torch.bfloat16, generator=g)
                   for _ in range(3))
        ref = F.scaled_dot_product_attention(q, k, v).float()
        got = ck.int8_attention(q, k, v).float()
        cos = F.cosine_similarity(ref.flatten(), got.flatten(), dim=0).item()
        rel = ((ref - got).norm() / ref.norm()).item()
        self.caps["sage_check"] = {"cos": round(cos, 5), "rel_err": round(rel, 5)}
        if cos < min_cos:
            raise AttentionUnavailable(f"INT8 attention self-check failed (cosine {cos:.4f} < {min_cos})")

    def __call__(self, q, k, v):
        """q [B,Lq,H,D], k/v [B,Lk,H,D] -> [B,Lq,H,D]."""
        import torch.nn.functional as F
        from torch.nn.attention import sdpa_kernel

        qt, kt, vt = (x.transpose(1, 2) for x in (q, k, v))
        if self.resolved is None:
            self.setup(q.device)
        if not self.reported:
            self.reported = True
            try:
                self.log(f"Attention for {tuple(qt.shape)}: active backend list {self.resolved}; "
                         f"PyTorch's unrestricted choice would be {_fused_choice(qt, kt, vt)}")
            except Exception:
                pass
        self.stats["calls"] += 1
        if self.mode == "sage":
            import comfy_kitchen as ck

            try:
                return ck.int8_attention(qt, kt, vt).transpose(1, 2)
            except (RuntimeError, ValueError, NotImplementedError) as error:
                if not self.fallback:
                    raise
                return self._fallback_call(qt, kt, vt, f"sage:{type(error).__name__}")
        if self.mode == "reference":
            size = qt.shape[0] * qt.shape[1] * qt.shape[2] * kt.shape[2] * 4
            if size > REFERENCE_LIMIT_BYTES:
                raise AttentionUnavailable(f"--attention reference would allocate {size / 2**30:.1f} GiB "
                                           "for the score matrix; it is for small tests only")
        try:
            with sdpa_kernel(self.backends):
                out = F.scaled_dot_product_attention(qt, kt, vt, dropout_p=0.0, is_causal=False)
        except RuntimeError as error:
            if not self.fallback or self.mode in ("efficient", "reference", "auto"):
                raise
            return self._fallback_call(qt, kt, vt, f"{self.mode}:shape{tuple(qt.shape[2:])}x{kt.shape[2]}")
        return out.transpose(1, 2)

    def _fallback_call(self, qt, kt, vt, reason):
        import torch.nn.functional as F
        from torch.nn.attention import SDPBackend, sdpa_kernel

        self.stats["fallback_calls"] += 1
        if reason not in self.stats["reasons"]:
            self.log(f"Attention fallback to memory-efficient SDPA ({reason})")
        self._note(reason)
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            out = F.scaled_dot_product_attention(qt, kt, vt, dropout_p=0.0, is_causal=False)
        return out.transpose(1, 2)


def attention_flops(tokens: int, heads: int = 40, head_dim: int = 128, kv_tokens: int | None = None) -> float:
    kv = kv_tokens or tokens
    return 4.0 * tokens * kv * heads * head_dim


def scores_bytes_math(tokens: int, heads: int = 40) -> float:
    return float(tokens) * tokens * heads * 2


__all__ = ["Attention", "AttentionUnavailable", "MODES", "probe", "attention_flops", "scores_bytes_math", "math"]
