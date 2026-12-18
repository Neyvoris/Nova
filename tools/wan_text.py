"""Round V7 (text): umT5-XXL with real block streaming and a prompt-embedding cache.

Root cause of the 10.71 GiB T5 peak: tools/wan_video.py called
apply_group_offloading(text_encoder, offload_type="block_level", num_blocks_per_group=4,
use_stream=True). diffusers' block-level offloading only groups ModuleList children of the
module it receives; UMT5EncoderModel has `shared` and `encoder` as children (the 24 layers live
at encoder.block), so nothing was grouped and the whole encoder (~10.6 GiB BF16) was onloaded
as one "unmatched" group. (The warning about num_blocks_per_group=4 -> 1 in the log is
unrelated noise.)

This module:
  * keeps the 2 GiB `shared` embedding on the CPU and looks up the 512 token rows there,
  * streams encoder.block[0..23] through the GPU with wan_stream.BlockStreamer (2 slots,
    ~0.4 GiB each) or, as fallback, diffusers group offloading applied to encoder.block's
    parent correctly (block_modules=["encoder"]),
  * reproduces WanImageToVideoPipeline._get_t5_prompt_embeds exactly (prompt_clean, padding,
    truncation to 512, zeroing beyond the real length),
  * caches the result on disk keyed by prompt text + max length + tokenizer/encoder identity
    (bounded LRU, CPU tensors), so an identical prompt skips loading T5 entirely.
With CFG 1.0 (LightX2V) the negative prompt is never encoded (already true before this round).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path


def encoder_identity(support: Path) -> str:
    """Identity of tokenizer + text encoder files (names, sizes, mtimes; no hashing of 11 GB)."""
    parts = []
    for sub in ("tokenizer", "text_encoder"):
        d = Path(support) / sub
        if d.is_dir():
            for f in sorted(d.iterdir()):
                if f.is_file():
                    st = f.stat()
                    parts.append(f"{sub}/{f.name}:{st.st_size}:{int(st.st_mtime)}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


class EmbeddingCache:
    def __init__(self, folder: Path, max_entries: int = 64, enabled: bool = True):
        self.folder = Path(folder)
        self.max_entries = max_entries
        self.enabled = enabled and max_entries > 0

    def key(self, prompt: str, max_len: int, identity: str) -> str:
        h = hashlib.sha256()
        h.update(json.dumps({"p": prompt, "n": max_len, "id": identity, "v": 1}, ensure_ascii=False).encode())
        return h.hexdigest()

    def get(self, key: str):
        if not self.enabled:
            return None
        f = self.folder / f"{key}.pt"
        if not f.is_file():
            return None
        try:
            import torch

            t = torch.load(str(f), map_location="cpu", weights_only=True)
            os.utime(f, None)               # LRU touch
            return t
        except Exception:
            return None

    def put(self, key: str, tensor) -> None:
        if not self.enabled:
            return
        import torch

        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.folder / f"{key}.tmp"
        torch.save(tensor.detach().cpu().contiguous(), str(tmp))
        os.replace(tmp, self.folder / f"{key}.pt")
        files = sorted(self.folder.glob("*.pt"), key=lambda p: p.stat().st_mtime)
        for old in files[:-self.max_entries]:
            try:
                old.unlink()
            except OSError:
                pass


def prompt_tokens(tokenizer, prompt: str, max_len: int = 512):
    from diffusers.pipelines.wan.pipeline_wan_i2v import prompt_clean

    text = [prompt_clean(prompt)]
    t = tokenizer(text, padding="max_length", max_length=max_len, truncation=True, add_special_tokens=True,
                  return_attention_mask=True, return_tensors="pt")
    return t.input_ids, t.attention_mask


def encode_streamed(support: Path, prompt: str, device, max_len: int = 512, mode: str = "custom",
                    tokenizer=None, telemetry=None, log=print):
    """Return prompt_embeds [1, max_len, 4096] BF16 on the CPU, exactly like the pipeline."""
    import gc

    import torch
    from transformers import AutoTokenizer, UMT5EncoderModel

    t0 = time.perf_counter()
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(str(Path(support) / "tokenizer"))
    ids, mask = prompt_tokens(tokenizer, prompt, max_len)
    real = int(mask.gt(0).sum())
    full = len(tokenizer(prompt).input_ids)
    if full > max_len:
        log(f"Prompt is {full} tokens; Wan's umT5 encoder reads the first {max_len}, the rest is ignored")
    te = UMT5EncoderModel.from_pretrained(str(Path(support) / "text_encoder"), torch_dtype=torch.bfloat16,
                                          low_cpu_mem_usage=True)
    te.eval().requires_grad_(False)
    load_s = time.perf_counter() - t0
    if telemetry is not None:
        telemetry.mark("t5_load", load_s)
    t1 = time.perf_counter()
    streamer = None
    try:
        with torch.inference_mode():
            emb = te.shared(ids)                                  # CPU gather of 512 rows (exact lookup)
            if device.type == "cuda":
                if mode == "custom":
                    from wan_stream import BlockStreamer, move_module_tensors

                    move_module_tensors(te.encoder, device, recurse_skip=("block", "embed_tokens"))
                    streamer = BlockStreamer(te.encoder.block, device, slots=2, telemetry=telemetry, log=log)
                else:
                    from diffusers.hooks import apply_group_offloading

                    apply_group_offloading(te, onload_device=device, offload_type="block_level",
                                           num_blocks_per_group=1, use_stream=True, low_cpu_mem_usage=True,
                                           block_modules=["encoder"])
            out = te.encoder(inputs_embeds=emb.to(device), attention_mask=mask.to(device)).last_hidden_state
            out = out.to(dtype=torch.bfloat16)
            out = torch.cat([out[0, :real], out.new_zeros(max_len - real, out.shape[-1])]).unsqueeze(0).cpu()
    finally:
        if streamer is not None:
            streamer.close()
        del te
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if telemetry is not None:
        telemetry.mark("t5_encode", time.perf_counter() - t1)
    log(f"umT5 encoded ({real} tokens) in {time.perf_counter() - t1:.1f} s after {load_s:.1f} s load; "
        "text encoder freed")
    return out
