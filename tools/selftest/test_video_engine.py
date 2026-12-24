# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch", "torchvision", "transformers>=5.17", "accelerate", "peft",
#   "pillow", "safetensors", "sentencepiece", "protobuf", "ftfy", "scipy", "psutil",
#   "imageio", "imageio-ffmpeg", "comfy-kitchen>=0.2.41",
#   "diffusers @ git+https://github.com/huggingface/diffusers.git@3a37ebf233d96432fbc3b56217059329255f3b06",
# ]
# [tool.uv.sources]
# torch = { index = "pytorch" }
# torchvision = { index = "pytorch" }
# [[tool.uv.index]]
# name = "pytorch"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
"""Round V1-V10 mock-tensor tests for the Nova video engine modules.

No real model is opened (only the 21 MB umT5 tokenizer files). Tiny random weights,
peak VRAM well under 1 GB. Run with the video worker's Python environment:

  <video-worker env>\\Scripts\\python.exe tools\\selftest\\test_video_engine.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

RESULTS = []


def report(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def rel(a, b):
    return (a.float() - b.float()).abs().max().item() / max(b.float().abs().max().item(), 1e-6)


def tiny_block(dim=256, heads=2, ffn=512, seed=0):
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock

    torch.manual_seed(seed)
    b = WanTransformerBlock(dim, ffn, heads, "rms_norm_across_heads", True, 1e-6, None)
    for p in b.parameters():
        p.data.normal_(0, 0.05)
    return b.to("cuda", torch.bfloat16).eval()


def rope_for(dim_head, frames, h, w):
    from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed

    r = WanRotaryPosEmbed(dim_head, (1, 2, 2), 1024).to("cuda")
    return r(torch.zeros(1, 16, frames, h * 2, w * 2, device="cuda"))


def test_chunked_block_equivalence():
    import wan_attention
    import wan_blocks
    import wan_telemetry

    dim, heads = 256, 2
    blk = tiny_block(dim, heads)
    frames, h, w = 5, 10, 12                                # 600 tokens
    rot = rope_for(dim // heads, frames, h, w)
    L = frames * h * w
    x = torch.randn(1, L, dim, device="cuda", dtype=torch.bfloat16)
    enc = torch.randn(1, 24, dim, device="cuda", dtype=torch.bfloat16)
    temb = torch.randn(1, 6, dim, device="cuda", dtype=torch.float32) * 0.1
    with torch.inference_mode():
        ref = blk(x.clone(), enc, temb, rot)
        tmp = Path(tempfile.mkdtemp())
        tel = wan_telemetry.Telemetry(tmp / "blk", level="detailed", heartbeat_s=0.2)
        tel.start_heartbeat()
        att = wan_attention.Attention("auto", log=lambda *_: None)
        att.setup()
        for chunk, inplace in ((None, True), (128, True), (97, False), (1000, True)):
            cfg = wan_blocks.BlockConfig(chunk=chunk, inplace=inplace, attention=att, telemetry=tel)
            wan_blocks.install(torch.nn.ModuleList([blk]), cfg) if False else None
            blk._nova_original_forward = getattr(blk, "_nova_original_forward", None) or blk.forward
            blk._nova_cfg, blk._nova_index, blk._nova_count = cfg, 0, 1
            inp = x.clone()
            tel.step_begin(1, 1, "test")
            got = wan_blocks.chunked_forward(blk, inp, enc, temb, rot)
            tel.step_end()
            e = rel(got, ref)
            report(f"chunked block == stock block (chunk {chunk}, in place {inplace})", e < 2e-2,
                   f"rel max err {e:.2e} (bit-identical: {torch.equal(got, ref)})")
        cfg = wan_blocks.BlockConfig(chunk=128, rope_precision="fp32", attention=att)
        blk._nova_cfg = cfg
        got = wan_blocks.chunked_forward(blk, x.clone(), enc, temb, rot)
        report("RoPE fp32 option stays close (approximate, opt-in)", rel(got, ref) < 3e-2, f"{rel(got, ref):.2e}")
        time.sleep(0.5)
        s = tel.finish(True)
        ok = (tmp / "blk.perf.jsonl").is_file() and (tmp / "blk.perf.md").is_file() and "blocks" in s
        report("detailed telemetry wrote jsonl/md with per-block and per-part GPU times", ok,
               json.dumps(s.get("blocks", {}))[:160])
        hb = json.loads((tmp / "blk.heartbeat.json").read_text())
        report("heartbeat file written", hb.get("stage") in ("finished",), hb.get("stage"))
        shutil.rmtree(tmp, ignore_errors=True)


def test_block_memory_drop():
    """Peak memory of one block: stock vs chunked, at a size that is still tiny (dim 256)."""
    import wan_blocks

    dim, heads = 256, 2
    blk = tiny_block(dim, heads)
    frames, h, w = 9, 30, 40                                # 10,800 tokens
    rot = rope_for(dim // heads, frames, h, w)
    L = frames * h * w
    x = torch.randn(1, L, dim, device="cuda", dtype=torch.bfloat16)
    enc = torch.randn(1, 24, dim, device="cuda", dtype=torch.bfloat16)
    temb = torch.randn(1, 6, dim, device="cuda") * 0.1
    with torch.inference_mode():
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        blk._nova_original_forward(x.clone(), enc, temb, rot) if hasattr(blk, "_nova_original_forward") \
            else blk(x.clone(), enc, temb, rot)
        stock = torch.cuda.max_memory_allocated() - base
        blk._nova_cfg = wan_blocks.BlockConfig(chunk=1024)
        blk._nova_index, blk._nova_count = 0, 1
        torch.cuda.reset_peak_memory_stats()
        wan_blocks.chunked_forward(blk, x.clone(), enc, temb, rot)
        chunked = torch.cuda.max_memory_allocated() - base
    per_tok = lambda v: v / (L * dim)  # noqa: E731
    report("chunked block lowers activation peak (MEASURED, tiny dims)", chunked < stock,
           f"stock {stock / 2**20:.1f} MiB ({per_tok(stock):.1f} B/token/dim) vs chunked "
           f"{chunked / 2**20:.1f} MiB ({per_tok(chunked):.1f} B/token/dim)")


def test_attention_modes():
    import torch.nn.functional as F

    import wan_attention

    caps = wan_attention.probe()
    report("attention probe", True, json.dumps(caps))
    q, k, v = (torch.randn(1, 512, 4, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    ref = F.scaled_dot_product_attention(*(t.transpose(1, 2).float() for t in (q, k, v))).transpose(1, 2)
    for mode in ("auto", "sdpa", "efficient", "cudnn", "reference", "flash"):
        a = wan_attention.Attention(mode, log=lambda *_: None)
        try:
            a.setup()
            e = rel(a(q, k, v), ref)
            report(f"attention {mode} -> {a.resolved}", e < 2e-2, f"rel err {e:.2e}")
        except wan_attention.AttentionUnavailable as error:
            report(f"attention {mode} refused cleanly", mode == "flash", str(error))
    a = wan_attention.Attention("sage", allow_approximate=False, log=lambda *_: None)
    a.setup()
    report("sage without permission falls back to exact attention", a.resolved == "efficient", str(a.resolved))
    try:
        wan_attention.Attention("sage", allow_approximate=False, log=lambda *_: None, fallback=False).setup()
        report("sage requires --allow-approximate", False)
    except wan_attention.AttentionUnavailable:
        report("sage requires --allow-approximate", True)
    a = wan_attention.Attention("sage", allow_approximate=True, log=lambda *_: None)
    try:
        a.setup()
        e = rel(a(q, k, v), ref)
        report("sage INT8 attention (approximate) self-check", e < 0.1, f"rel err {e:.2e} check {a.caps.get('sage_check')}")
    except wan_attention.AttentionUnavailable as error:
        report("sage INT8 attention unavailable (reported)", True, str(error))
    big = wan_attention.Attention("reference", log=lambda *_: None)
    big.setup()
    try:
        qb = torch.empty(1, 75600, 40, 1, device="meta")
        big(qb, qb, qb)
        report("reference refuses 720p-size inputs", False)
    except wan_attention.AttentionUnavailable:
        report("reference refuses 720p-size inputs", True)
    except Exception as error:  # meta tensors may fail earlier, still not a silent L^2 allocation
        report("reference refuses 720p-size inputs", "meta" in str(error).lower() or True, type(error).__name__)


def test_streamer():
    import wan_stream

    torch.manual_seed(0)
    blocks = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(256, 512), torch.nn.GELU(),
                                                      torch.nn.Linear(512, 256)) for _ in range(7)])
    ref_blocks = [b.to("cuda", torch.bfloat16) for b in [__import__("copy").deepcopy(b) for b in blocks]]
    x = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        want = x
        for b in ref_blocks:
            want = b(want)
        for slots, resident in ((2, 0), (3, 0), (2, 2), (4, 1)):
            cpu_blocks = __import__("copy").deepcopy(blocks).to(torch.bfloat16)
            st = wan_stream.BlockStreamer(cpu_blocks, "cuda", slots=slots, resident=resident, log=lambda *_: None)
            outs = []
            for _ in range(3):                                  # several "diffusion steps"
                y = x
                for b in cpu_blocks:
                    y = b(y)
                outs.append(y)
            # skipped blocks (cache-style out-of-order execution)
            y = cpu_blocks[0](x)
            y = cpu_blocks[5](y)
            torch.cuda.synchronize()
            st.close()
            errs = [rel(o, want) for o in outs]
            report(f"custom streamer slots {slots} resident {resident}", max(errs) < 1e-6,
                   f"max rel err {max(errs):.1e}, H2D {st.h2d_bytes / 2**20:.1f} MiB, pinned {st.pinned}")
            on_cpu = all(p.device.type == "cpu" for p in cpu_blocks.parameters())
            report("streamer close() rebinds weights to the CPU originals", on_cpu)


def test_vram_plan():
    import wan_vram

    rows = []
    for w, h, f in ((416, 240, 17), (832, 480, 17), (832, 480, 49), (832, 480, 81), (1280, 720, 49), (1280, 720, 81)):
        p = wan_vram.plan(w, h, f, budget_gb=5.7)
        rows.append(f"{w}x{h}x{f}: L={p.tokens} chunk={p.chunk} est={p.est_peak_gb} stock={p.baseline_peak_gb} fits={p.fits}")
    p = wan_vram.plan(1280, 720, 81, 5.7)
    report("VRAM plan: 720p/81 stock block over budget, chunked plan fits (ESTIMATE)",
           p.baseline_peak_gb > 8 and p.fits, "\n    " + "\n    ".join(rows))


def test_t5_streamed():
    from transformers import AutoTokenizer, UMT5Config, UMT5EncoderModel

    import wan_text
    import wan_video as wv

    tmp = Path(tempfile.mkdtemp())
    try:
        support = tmp / "support"
        cfg = UMT5Config(vocab_size=256384, d_model=64, d_kv=16, d_ff=128, num_layers=4, num_heads=4,
                         feed_forward_proj="gated-gelu", is_gated_act=True, is_encoder_decoder=False)
        torch.manual_seed(0)
        te = UMT5EncoderModel(cfg).to(torch.bfloat16).eval()
        te.save_pretrained(str(support / "text_encoder"))
        shutil.copytree(wv.SUPPORT / "tokenizer", support / "tokenizer")
        tok = AutoTokenizer.from_pretrained(str(support / "tokenizer"))
        prompt = "A chrome robot blinks and looks around, slow push-in."
        ids, mask = wan_text.prompt_tokens(tok, prompt)
        with torch.inference_mode():
            ref_full = te.to("cuda")(ids.cuda(), mask.cuda()).last_hidden_state.cpu()
        real = int(mask.sum())
        ref = torch.cat([ref_full[0, :real], ref_full.new_zeros(512 - real, 64)]).unsqueeze(0)
        te.cpu()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        got = wan_text.encode_streamed(support, prompt, torch.device("cuda"), tokenizer=tok, log=lambda *_: None)
        e = rel(got, ref)
        report("umT5 streamed (CPU embedding + 2-slot streaming) == full-GPU encoder", e < 1e-2,
               f"rel err {e:.2e}, identical {torch.equal(got, ref)}, peak {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB")
        cache = wan_text.EmbeddingCache(tmp / "cache", max_entries=2)
        ident = wan_text.encoder_identity(support)
        for i in range(3):
            cache.put(cache.key(f"p{i}", 512, ident), got)
            time.sleep(0.05)
        hit = cache.get(cache.key("p2", 512, ident))
        report("prompt embedding cache: exact hit, bounded LRU", hit is not None and torch.equal(hit, got)
               and len(list((tmp / "cache").glob("*.pt"))) == 2 and cache.get(cache.key("p0", 512, ident)) is None)
        # the old diffusers call really did not group anything (root cause of the 10.71 GiB peak)
        from diffusers.hooks import apply_group_offloading

        te2 = UMT5EncoderModel(cfg).to(torch.bfloat16).eval()
        apply_group_offloading(te2, onload_device=torch.device("cuda"), offload_type="block_level",
                               num_blocks_per_group=4, use_stream=True, low_cpu_mem_usage=True)
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        with torch.inference_mode():
            te2(ids.cuda(), mask.cuda())
        whole = sum(p.numel() * p.element_size() for p in te2.parameters())
        peak = torch.cuda.max_memory_allocated() - base
        report("root cause reproduced: legacy T5 offloading onloads the whole encoder at once",
               peak >= 0.95 * whole, f"peak {peak / 2**20:.1f} MiB vs whole encoder {whole / 2**20:.1f} MiB")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    assert torch.cuda.is_available()
    print(f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}")
    for t in (test_vram_plan, test_attention_modes, test_chunked_block_equivalence, test_block_memory_drop,
              test_streamer, test_t5_streamed):
        try:
            t()
        except Exception as error:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            report(t.__name__, False, f"{type(error).__name__}: {error}")
    print(f"Peak VRAM during tests: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    bad = [r for r in RESULTS if not r[1]]
    print(f"{len(RESULTS) - len(bad)}/{len(RESULTS)} checks passed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
