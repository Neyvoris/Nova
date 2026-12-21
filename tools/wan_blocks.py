"""Rounds V2/V4/V6: exact, sequence-chunked execution of WanTransformerBlock.

The stock diffusers block (diffusers 0.44.0.dev0 @ 3a37ebf, transformer_wan.py) runs every
operation over the whole sequence at once and keeps many full-sequence temporaries alive:
FP32 copies for each LayerNorm/modulation/residual (4 B/elem), FP64 RoPE products
(x1*cos etc. promote BF16 x FP64 -> FP64, 8 B/elem), [L, 13824] FFN/LoRA intermediates.
At 720p/81 (L = 75,600) that is ~8.7 GiB of activations per block on an 8 GiB card.

This module replaces each block's forward with the same operations in the same order and
dtypes, applied to token chunks (every op except self-attention is per token):

  pass 1  K, V for self-attention over all tokens (chunked projections, norm_k, RoPE)
  pass 2  per query chunk: norm1+modulation, to_q, norm_q, RoPE, attention against the full
          K/V, to_out, gated FP32 residual  -> written back in place
  pass 3  per chunk: norm2, cross-attention against the 512 text tokens, residual
  pass 4  per chunk: norm3+modulation, FFN (with LoRA), gated FP32 residual

Full-sequence residents drop to hidden (2LD) + K,V (4LD). RoPE keeps FP64 by default
(bit-identical to the stock block); --rope-precision fp32 is an opt-in approximation.
Results are mathematically identical to the stock block; bit-level differences can only come
from cuBLAS picking a different GEMM algorithm for a different row count. The mock-tensor test
(tools/selftest/test_video_engine.py) checks the difference against the stock block.

Cancellation and oversubscription checks run at block boundaries (cheap host checks).
"""
from __future__ import annotations

import types
from dataclasses import dataclass, field


@dataclass
class BlockConfig:
    chunk: int | None = 8192            # tokens per chunk; None = whole sequence (still the 4-pass path)
    inplace: bool = True                # write results into the block input (False when caches keep inputs)
    rope_precision: str = "fp64"        # fp64 (exact, as Wan reference) | fp32 (approximate, opt-in)
    attention: object = None            # wan_attention.Attention
    telemetry: object = None            # wan_telemetry.Telemetry
    cancelled: object = None            # callable -> bool
    temporal: object = None
    reuse_kv: bool = False
    on_block: object = None             # V19.5: host-side callable run at every block start (RAM guard)
    stats: dict = field(default_factory=lambda: {"blocks": 0, "fallback": 0})


class BlockCancelled(Exception):
    pass


def _spans(n: int, c: int | None):
    c = n if not c or c >= n else c
    return [slice(i, min(i + c, n)) for i in range(0, n, c)]


def rope(x, cos, sin, precision: str = "fp64"):
    """Exactly diffusers' apply_rotary_emb (transformer_wan.py) on a chunk.

    x [B, c, H, D] (BF16), cos/sin [1, c, 1, D] (FP64 in diffusers on CUDA)."""
    import torch

    if precision == "fp32":
        cos = cos.float()
        sin = sin.float()
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    c = cos[..., 0::2]
    s = sin[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out.type_as(x)


def _attn_default(q, k, v):
    import torch.nn.functional as F

    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


def chunked_forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb):
    cfg: BlockConfig = self._nova_cfg
    tel = cfg.telemetry
    a1, a2 = self.attn1, self.attn2
    unsupported = (temb.ndim == 4 or a2.add_k_proj is not None or getattr(a1, "fused_projections", False)
                   or getattr(a2, "fused_projections", False) or rotary_emb is None)
    if unsupported:
        cfg.stats["fallback"] += 1
        return self._nova_original_forward(hidden_states, encoder_hidden_states, temb, rotary_emb)
    if cfg.cancelled is not None and cfg.cancelled():
        raise BlockCancelled()
    if cfg.on_block is not None:
        cfg.on_block()
    if tel is not None:
        tel.check()
        tel.block_begin(self._nova_index, self._nova_count)
    attn = cfg.attention or _attn_default
    context = getattr(attn, "context", None)        # V19.5: which attention/layer is running (precision policy)
    prec = cfg.rope_precision
    shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
        self.scale_shift_table + temb.float()).chunk(6, dim=1)
    x = hidden_states if cfg.inplace else hidden_states.clone()
    B, L, _ = x.shape
    heads = a1.heads
    spans = _spans(L, cfg.chunk)
    cos, sin = rotary_emb

    def norm_mod(s):
        return (self.norm1(x[:, s].float()) * (1 + scale_msa) + shift_msa).type_as(x)

    # pass 1: K, V of the self-attention over the whole sequence
    if tel is not None:
        tel.block_part("self_attn", "begin")
    if context is not None:
        context("self", self._nova_index)
    cached_norm = None
    k_full = v_full = None
    for s in spans:
        n = norm_mod(s)
        k = a1.norm_k(a1.to_k(n)).unflatten(2, (heads, -1))
        v = a1.to_v(n).unflatten(2, (heads, -1))
        k = rope(k, cos[:, s], sin[:, s], prec)
        if cfg.reuse_kv and len(spans) == 1:
            # One span already owns the full K/V. Avoid two full copies.
            k_full, v_full, cached_norm = k, v, n
            del n, k, v
            break
        if k_full is None:
            k_full = k.new_empty((B, L) + tuple(k.shape[2:]))
            v_full = v.new_empty((B, L) + tuple(v.shape[2:]))
        k_full[:, s] = k
        v_full[:, s] = v
        del n, k, v

    # pass 2: queries, attention, output projection, gated residual (in place, chunk by chunk:
    # chunk i only reads x[:, i] before writing it, and K/V already hold every token)
    for s in spans:
        n = norm_mod(s) if cached_norm is None else cached_norm
        cached_norm = None
        q = a1.norm_q(a1.to_q(n)).unflatten(2, (heads, -1))
        q = rope(q, cos[:, s], sin[:, s], prec)
        out = (cfg.temporal.call(attn, q, k_full, v_full, s, self._nova_index)
               if cfg.temporal else attn(q, k_full, v_full))
        o = out.flatten(2, 3).type_as(q)
        del out
        o = a1.to_out[1](a1.to_out[0](o))
        x[:, s] = (x[:, s].float() + o * gate_msa).type_as(x)
        del n, q, o
    del k_full, v_full
    if tel is not None:
        tel.block_part("self_attn", "end")
        tel.block_part("cross_attn", "begin")

    # pass 3: cross-attention to the text tokens (K/V once per block)
    if context is not None:
        context("cross", self._nova_index)
    ek = a2.norm_k(a2.to_k(encoder_hidden_states)).unflatten(2, (heads, -1))
    ev = a2.to_v(encoder_hidden_states).unflatten(2, (heads, -1))
    for s in spans:
        n = self.norm2(x[:, s].float()).type_as(x)
        q = a2.norm_q(a2.to_q(n)).unflatten(2, (heads, -1))
        o = attn(q, ek, ev).flatten(2, 3).type_as(q)
        o = a2.to_out[1](a2.to_out[0](o))
        x[:, s] = x[:, s] + o
        del n, q, o
    del ek, ev
    if tel is not None:
        tel.block_part("cross_attn", "end")
        tel.block_part("ffn", "begin")

    # pass 4: feed-forward with modulation and gated FP32 residual
    for s in spans:
        n = (self.norm3(x[:, s].float()) * (1 + c_scale_msa) + c_shift_msa).type_as(x)
        f = self.ffn(n)
        x[:, s] = (x[:, s].float() + f.float() * c_gate_msa).type_as(x)
        del n, f
    if tel is not None:
        tel.block_part("ffn", "end")
        tel.block_end(self._nova_index)
    cfg.stats["blocks"] += 1
    return x


def install(transformer, cfg: BlockConfig) -> int:
    """Patch every WanTransformerBlock of `transformer`. Call BEFORE any diffusers hook
    (group offloading, caches) is applied: diffusers hooks wrap the forward present at that time."""
    blocks = getattr(transformer, "blocks", None)
    if blocks is None:
        return 0
    n = len(blocks)
    for i, block in enumerate(blocks):
        if getattr(block, "_nova_original_forward", None) is None:
            block._nova_original_forward = block.forward
        block._nova_cfg = cfg
        block._nova_index = i
        block._nova_count = n
        block.forward = types.MethodType(chunked_forward, block)
    return n


def uninstall(transformer) -> None:
    for block in getattr(transformer, "blocks", []):
        orig = getattr(block, "_nova_original_forward", None)
        if orig is not None:
            block.forward = orig
            block._nova_original_forward = None


def install_telemetry_only(transformer, telemetry, cancelled=None) -> int:
    """Baseline engine: keep the stock block math, only report block index (and allow cancel)."""
    blocks = getattr(transformer, "blocks", None)
    if blocks is None or telemetry is None:
        return 0
    n = len(blocks)

    def make(i):
        def pre(module, args):
            if cancelled is not None and cancelled():
                raise BlockCancelled()
            telemetry.check()
            telemetry.block_begin(i, n)

        def post(module, args, out):
            telemetry.block_end(i)
        return pre, post

    for i, block in enumerate(blocks):
        pre, post = make(i)
        block.register_forward_pre_hook(pre)
        block.register_forward_hook(post)
    return n
