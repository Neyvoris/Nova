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
"""Model-free self-test for wan_video.py.

Builds TINY random-weight stand-ins (2 blocks, width 64) written in the exact
key layout and FP8 format of the rzgar checkpoints, a tiny LightX2V-style
LoRA, a tiny VAE and a tiny umT5, then runs the real code path: FP8 load,
LoRA attach, block streaming on a CUDA side stream, high->low swap and tiled
decode. The real Wan weights are never opened. Uses well under 1 GB of VRAM.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).parent))
import wan_video as wv  # noqa: E402

TINY = dict(added_kv_proj_dim=None, attention_head_dim=16, cross_attn_norm=True, eps=1e-6, ffn_dim=96,
            freq_dim=256, image_dim=None, in_channels=36, num_attention_heads=4, num_layers=2,
            out_channels=16, patch_size=[1, 2, 2], pos_embed_seq_len=None, qk_norm="rms_norm_across_heads",
            rope_max_seq_len=1024, text_dim=32)
TO_ORIGINAL = [  # inverse of diffusers' convert_wan_transformer_to_diffusers
    ("condition_embedder.time_embedder.linear_1", "time_embedding.0"),
    ("condition_embedder.time_embedder.linear_2", "time_embedding.2"),
    ("condition_embedder.text_embedder.linear_1", "text_embedding.0"),
    ("condition_embedder.text_embedder.linear_2", "text_embedding.2"),
    ("condition_embedder.time_proj", "time_projection.1"),
    ("attn2", "cross_attn"), ("attn1", "self_attn"), (".to_out.0.", ".o."), (".to_q.", ".q."),
    (".to_k.", ".k."), (".to_v.", ".v."), ("ffn.net.0.proj", "ffn.0"), ("ffn.net.2", "ffn.2"),
    ("proj_out", "head.head"), ("norm2", "norm__x"), ("norm3", "norm2"), ("norm__x", "norm3"),
]
MARKER = torch.tensor(list(b'{"format": "float8_e4m3fn"}'), dtype=torch.uint8)


def original_name(key: str) -> str:
    for a, b in TO_ORIGINAL:
        key = key.replace(a, b)
    if key == "scale_shift_table":
        key = "head.modulation"
    key = key.replace(".scale_shift_table", ".modulation")
    return wv.TRANSFORMER_PREFIX + key


def write_comfy_fp8(model, path: Path):
    """Write a diffusers Wan model in the rzgar/ComfyUI scaled-FP8 layout; return dequantized reference."""
    from safetensors.torch import save_file

    linears = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    out, ref = {}, {}
    for name, value in model.state_dict().items():
        module = name.rsplit(".", 1)[0]
        okey = original_name(name)
        if module in linears and name.endswith(".weight"):
            scale = value.float().abs().max() / 448.0
            q = (value.float() / scale).to(torch.float8_e4m3fn)
            out[okey] = q
            out[okey[:-len(".weight")] + ".weight_scale"] = scale.reshape(())
            out[okey[:-len(".weight")] + ".comfy_quant"] = MARKER.clone()
            ref[name] = q.float() * scale
        else:
            out[okey] = value.to(torch.float16)
            ref[name] = out[okey].float()
    out["vae.conv1.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)  # embedded VAE must be skipped
    save_file(out, str(path), metadata={"model_type": "tiny-selftest"})
    return ref


def write_lora(model, path: Path, rank=4, seed=0):
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(seed)
    out, deltas = {}, {}
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and name.startswith("blocks."):
            base = original_name(name + ".weight")[len("model."):-len(".weight")]
            a = (torch.randn(rank, m.in_features, generator=g) * 0.05).half()
            b = (torch.randn(m.out_features, rank, generator=g) * 0.05).half()
            out[base + ".lora_A.weight"], out[base + ".lora_B.weight"] = a, b
            deltas[name + ".weight"] = b.float() @ a.float()
    save_file(out, str(path))
    return deltas


def reference_model(ref_state, deltas=None):
    from diffusers import WanTransformer3DModel

    m = WanTransformer3DModel(**TINY)
    state = {k: v + (deltas or {}).get(k, 0) for k, v in ref_state.items()}
    m.load_state_dict(state)
    return m.to("cuda", torch.bfloat16).eval()


def check(name, a, b, tol):
    err = (a.float() - b.float()).abs().max().item() / max(b.float().abs().max().item(), 1e-6)
    print(f"  {name}: relative max error {err:.4f} {'OK' if err < tol else 'FAIL'}")
    if err >= tol:
        raise SystemExit(f"FAILED: {name}")


def main():
    from diffusers import AutoencoderKLWan, WanTransformer3DModel
    from PIL import Image
    from transformers import UMT5Config, UMT5EncoderModel

    assert torch.cuda.is_available(), "CUDA needed for the streaming test"
    torch.manual_seed(0)
    tmp = Path(tempfile.mkdtemp(prefix="wan-selftest-"))
    try:
        support = tmp / "support"
        for sub in ("transformer", "transformer_2"):
            (support / sub).mkdir(parents=True)
            (support / sub / "config.json").write_text(json.dumps({"_class_name": "WanTransformer3DModel", **TINY}))
        (support / "scheduler").mkdir()
        shutil.copy(wv.SUPPORT / "scheduler" / "scheduler_config.json", support / "scheduler")

        print("1. FP8 load + block streaming vs dequantized reference")
        src_high, src_low = WanTransformer3DModel(**TINY), WanTransformer3DModel(**TINY)
        ref_high = write_comfy_fp8(src_high, tmp / "high.safetensors")
        ref_low = write_comfy_fp8(src_low, tmp / "low.safetensors")
        x = torch.randn(1, 36, 3, 16, 16, device="cuda", dtype=torch.bfloat16)
        t = torch.tensor([900.0], device="cuda")
        txt = torch.randn(1, 8, 32, device="cuda", dtype=torch.bfloat16)
        wv.set_fp8_matmul(False)
        m = wv.load_expert(tmp / "high.safetensors", support, "transformer", None, 1.0,
                           onload=torch.device("cuda"), blocks_per_group=1, pin_all=False)
        with torch.inference_mode():
            got = m(hidden_states=x, timestep=t, encoder_hidden_states=txt, return_dict=False)[0]
            got2 = m(hidden_states=x, timestep=t, encoder_hidden_states=txt, return_dict=False)[0]
            want = reference_model(ref_high)(hidden_states=x, timestep=t, encoder_hidden_states=txt,
                                             return_dict=False)[0]
        check("BF16 path", got, want, 0.03)
        check("repeat after offload cycle", got2, got, 1e-3)
        wv.set_fp8_matmul(True)
        with torch.inference_mode():
            fp8 = m(hidden_states=x, timestep=t, encoder_hidden_states=txt, return_dict=False)[0]
        check("FP8 tensor-core path", fp8, want, 0.15)
        wv.set_fp8_matmul(False)
        del m

        print("1b. Round V2-V4: exact chunked blocks + custom double-buffered streamer on the FP8 expert")
        import wan_attention
        import wan_blocks

        att = wan_attention.Attention("auto", log=lambda *_: None)
        att.setup()
        for stream, slots, resident in (("diffusers", 2, 0), ("custom", 2, 0), ("custom", 3, 1)):
            bc = wan_blocks.BlockConfig(chunk=7, attention=att)
            m = wv.load_expert(tmp / "high.safetensors", support, "transformer", None, 1.0,
                               onload=torch.device("cuda"), blocks_per_group=1, pin_all=False, blocks_cfg=bc,
                               weight_stream=stream, stream_slots=slots, resident_blocks=resident)
            with torch.inference_mode():
                a1 = m(hidden_states=x, timestep=t, encoder_hidden_states=txt, return_dict=False)[0]
                a2 = m(hidden_states=x, timestep=t, encoder_hidden_states=txt, return_dict=False)[0]
            check(f"chunked + {stream} streaming (slots {slots}, resident {resident}) vs stock", a1, got, 1e-3)
            check(f"  second pass ({stream})", a2, a1, 1e-6)
            assert bc.stats["blocks"] >= 4 and bc.stats["fallback"] == 0, bc.stats
            wv.free(m)
            del m

        print("2. LightX2V-style LoRA (comfy key format) on the FP8 expert")
        deltas = write_lora(src_high, tmp / "lora_high.safetensors")
        write_lora(src_low, tmp / "lora_low.safetensors", seed=1)
        assert wv.check_lora(tmp / "lora_high.safetensors", wv.read_header(tmp / "high.safetensors")) == 20
        m = wv.load_expert(tmp / "high.safetensors", support, "transformer", tmp / "lora_high.safetensors", 1.0,
                           onload=torch.device("cuda"), blocks_per_group=1, pin_all=False)
        with torch.inference_mode():
            got = m(hidden_states=x, timestep=t, encoder_hidden_states=txt, return_dict=False)[0]
            want = reference_model(ref_high, deltas)(hidden_states=x, timestep=t, encoder_hidden_states=txt,
                                                     return_dict=False)[0]
            no_lora = reference_model(ref_high)(hidden_states=x, timestep=t, encoder_hidden_states=txt,
                                                return_dict=False)[0]
        check("LoRA output vs merged reference", got, want, 0.03)
        diff = (want.float() - no_lora.float()).abs().max().item()
        print(f"  LoRA changes the output by {diff:.4f} (must be > 0)")
        assert diff > 0
        del m

        print("3. Full pipeline: text -> high expert -> swap -> low expert -> tiled decode")
        vae = AutoencoderKLWan(base_dim=16, z_dim=16, dim_mult=[1, 2, 2, 2], num_res_blocks=1,
                               temperal_downsample=[False, True, True])
        te = UMT5EncoderModel(UMT5Config(vocab_size=256384, d_model=32, d_kv=8, d_ff=64, num_layers=2,
                                         num_heads=4, feed_forward_proj="gated-gelu", is_gated_act=True,
                                         is_encoder_decoder=False)).to(torch.bfloat16)
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(wv.SUPPORT / "tokenizer"))
        Image.new("RGB", (80, 48), (200, 80, 40)).save(tmp / "frame.png")
        paths = dict(support=support, high=tmp / "high.safetensors", low=tmp / "low.safetensors",
                     lora_high=tmp / "lora_high.safetensors", lora_low=tmp / "lora_low.safetensors",
                     vae=vae, text_encoder=te.to("cuda"), tokenizer=tok)
        runs = (([], "baseline"), ([], "optimized"), (["--weight-stream", "custom", "--chunk", "16"], "optimized"),
                (["--no-lightx2v", "--steps", "6"], "baseline"), (["--no-lightx2v", "--steps", "6"], "optimized"))
        lat = {}
        for n, (extra, engine) in enumerate(runs):
            lat_path = tmp / f"lat{n}.pt"
            args = wv.parse(["--image", str(tmp / "frame.png"), "--prompt", "a test", "--width", "64",
                             "--height", "48", "--frames", "9", "--out", str(tmp / f"out{n}.mp4"),
                             "--engine", engine, "--save-latents", str(lat_path), "--seed", "7", *extra])
            out = wv.generate(args, dict(paths))
            meta = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
            assert out.stat().st_size > 0
            assert Path(str(out.with_suffix("")) + ".perf.md").is_file(), "performance report missing"
            lat[n] = torch.load(str(lat_path))
            print(f"  {engine} {'LightX2V' if '--no-lightx2v' not in extra else 'base CFG'} {extra} wrote {out.name}, "
                  f"boundary {meta['boundary_ratio']}, steps {meta.get('step_seconds')}")
        check("latents optimized vs baseline (LightX2V)", lat[1], lat[0], 1e-3)
        check("latents custom streamer vs baseline (LightX2V)", lat[2], lat[0], 1e-3)
        check("latents optimized vs baseline (base CFG)", lat[4], lat[3], 1e-3)
        print(f"Peak VRAM during self-test: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
        print("ALL SELF-TESTS PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
