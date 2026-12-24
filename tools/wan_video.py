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
"""Wan 2.2 I2V A14B Uncensored (rzgar) on an 8 GB GPU.

The selected checkpoints are loaded exactly as published: ComfyUI scaled FP8
(E4M3FN weights + per-tensor FP32 scale) read by diffusers' native Comfy
quantizer. Nothing is requantized and the files are opened read-only.

Memory plan for RTX 4060 8 GB / 24 GB RAM:
  1. umT5-XXL text encoder (BF16) streams block by block to the GPU, encodes the
     prompt, then is freed before any transformer is loaded.
  2. High-noise expert (14.5 GB FP8) is read into RAM and streamed to the GPU
     one transformer block at a time on a side CUDA stream (the next block
     copies while the current one computes).
  3. At the high/low boundary the high expert is freed completely, then the
     low-noise expert is loaded the same way. Only one expert is ever in RAM.
  4. The low expert is freed, then the Wan 2.1 VAE decodes with tiling.

No model is loaded by --plan; it only checks files, headers and the schedule.

Round V1-V10 (2026-12-18): --engine optimized (default) adds the VRAM governor with a hard
allocator cap (wan_vram.py), the exact sequence-chunked transformer block (wan_blocks.py),
explicit attention selection (wan_attention.py), really streamed umT5 + prompt cache
(wan_text.py), early VAE release, telemetry/heartbeat (wan_telemetry.py) and an optional
custom weight streamer (wan_stream.py). --engine baseline restores the pre-V1 block path.

Round V11-V15 (2026-12-19): --speed-profile quality|balanced|turbo-fp8|auto (wan_profiles.py,
default quality = unchanged behaviour), automatic fallbacks, adaptive GPU residency
(wan_residency.py), FP8 GEMM counters + kernel audit (wan_fp8.py), VAE tiling/precision/progress
(wan_vae.py), auto performance controller + measured history (wan_autotune.py), live ETA with an
error band, and the expert-release fix (the high-noise expert used to stay in RAM until the end).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import math
import json
import os
import struct
import sys
import time
from pathlib import Path

def _nova_models_dir():
    """Models folder: NOVA_MODELS_DIR, else "models_dir" in nova.config.json
    (written by Install-Nova.cmd), else <repo>\\models."""
    import json as _json, os as _os
    from pathlib import Path as _Path
    env = _os.environ.get("NOVA_MODELS_DIR")
    if env:
        return _Path(env)
    repo = _Path(__file__).resolve().parents[1]
    try:
        cfg = _json.loads((repo / "nova.config.json").read_text(encoding="utf-8-sig"))
        if cfg.get("models_dir"):
            return _Path(cfg["models_dir"])
    except (OSError, ValueError):
        pass
    return repo / "models"


ROOT = Path(os.environ.get("WAN_ROOT", str(_nova_models_dir() / "Wan2.2-I2V-A14B-Uncensored")))
SUPPORT = ROOT / "diffusers"
HIGH = ROOT / "Wan2.2_I2V_High_R1.safetensors"
LOW = ROOT / "Wan2.2_I2V_Low_R1.safetensors"
LORA_HIGH = ROOT / "_lightx2v" / "Wan2.2_LightX2V_high_n54vv.safetensors"
LORA_LOW = ROOT / "_lightx2v" / "Wan2.2_LightX2V_low_n54vv.safetensors"
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "wan"

# SHA-256 from the Hugging Face LFS pointers at the pinned revisions.
EXPECTED = {
    HIGH.name: (14548610448, "f0d7e6ace6b16d945588124bd384afa9b74f004c8f537d7176ac86a62a370cd1"),
    LOW.name: (14548610448, "0aca667baee6778177c61b9a4e48b484cfcfabd53f8135aab746b1ab8a6505ea"),
    LORA_HIGH.name: (1245752600, "13be3b91290212ada7f9097d7aa1c1354493004952a65794acafa0e9f66122ac"),
    LORA_LOW.name: (1245752600, "85fb420fdcd219c08fed2432f932179103546ac2c55a463feffecdce1c6a6f5d"),
}
TRANSFORMER_PREFIX = "model.diffusion_model."

DEFAULT_NEGATIVE = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


# ----------------------------------------------------------------- helpers
_LIVE = {"console": None, "file": None}     # V16: in-process CMD dashboard (direct runs in a console)


def _live_print(line: str) -> None:
    con = _LIVE["console"]
    fh = _LIVE["file"]
    if fh is not None:
        try:
            fh.write(line + "\n")
            fh.flush()
        except (OSError, ValueError):
            pass
    if con is None:
        print(line, flush=True)
        return
    import shutil

    cols = shutil.get_terminal_size((80, 30)).columns
    con.print_above(line if len(line) < cols else line[:max(cols - 4, 20)] + "...")


def log(msg: str) -> None:
    stamp = time.strftime("%H:%M:%S")
    extra = ""
    try:
        import psutil

        vm = psutil.virtual_memory()
        extra = f" | RAM used {vm.used / 2**30:.1f} / {vm.total / 2**30:.1f} GB"
        if "torch" in sys.modules:
            import torch

            if torch.cuda.is_available() and torch.cuda.is_initialized():
                extra += (f" | VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GB"
                          f" (peak {torch.cuda.max_memory_allocated() / 2**30:.2f})")
    except Exception:
        pass
    _live_print(f"[{stamp}] {msg}{extra}")


def read_header(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(64 << 20):
            h.update(chunk)
    return h.hexdigest()


def check_checkpoint(path: Path, verify: bool) -> dict:
    """Validate a base expert by its header (and optionally SHA-256)."""
    if not path.is_file():
        raise FileNotFoundError(path)
    size, digest = EXPECTED[path.name]
    if path.stat().st_size != size:
        raise ValueError(f"{path.name}: size {path.stat().st_size} != {size} (incomplete download?)")
    if verify:
        log(f"SHA-256 {path.name} ...")
        got = sha256(path)
        if got != digest:
            raise ValueError(f"{path.name}: SHA-256 {got} != {digest}")
    header = read_header(path)
    meta = header.pop("__metadata__", {}) or {}
    blocks = {k.split(".")[3] for k in header if k.startswith(TRANSFORMER_PREFIX + "blocks.")}
    fp8 = [k for k, v in header.items() if v["dtype"] == "F8_E4M3"]
    emb = header[TRANSFORMER_PREFIX + "patch_embedding.weight"]["shape"]
    if len(blocks) != 40 or emb[:2] != [5120, 36] or len(fp8) != 406:
        raise ValueError(f"{path.name} is not a Wan2.2 I2V A14B FP8 expert (blocks={len(blocks)}, emb={emb})")
    return {"model_type": meta.get("model_type"), "fp8_linears": len(fp8)}


def check_lora(path: Path, base_header: dict) -> int:
    """Every LoRA target must be a Linear in the selected checkpoint with matching shape."""
    header = read_header(path)
    header.pop("__metadata__", None)
    targets = 0
    for key, value in header.items():
        if not key.endswith(".lora_A.weight"):
            continue
        base = TRANSFORMER_PREFIX + key[len("diffusion_model."):-len(".lora_A.weight")] + ".weight"
        if base not in base_header:
            raise ValueError(f"{path.name}: {key} has no matching layer in the base model")
        out_f, in_f = base_header[base]["shape"]
        rank, a_in = value["shape"]
        b_out, b_rank = header[key.replace("lora_A", "lora_B")]["shape"]
        if (a_in, b_out, b_rank) != (in_f, out_f, rank):
            raise ValueError(f"{path.name}: {key} shape mismatch")
        targets += 1
    return targets


# --------------------------------------------------------------- schedules
def comfy_beta_sigmas(steps: int, shift: float, alpha: float = 0.6, beta: float = 0.6) -> list[float]:
    """ComfyUI ModelSamplingSD3(shift) + 'beta' scheduler, as in the author's workflow."""
    import numpy as np
    import scipy.stats

    table = [shift * t / (1 + (shift - 1) * t) for t in (np.arange(1, 1001) / 1000)]
    ts = np.rint(scipy.stats.beta.ppf(1 - np.linspace(0, 1, steps, endpoint=False), alpha, beta) * 999)
    sigmas, last = [], -1
    for t in ts:
        if t != last:
            sigmas.append(float(table[int(t)]))
        last = t
    return sigmas


def sde_low_step(sample, velocity, sigma: float, sigma_next: float, noise=None):
    """One 'dpmpp_2m_sde' step (eta 1, first order) for a flow model, as ComfyUI runs it in the low-noise half of the
    checkpoint author's workflow: predict the clean video, then return to sigma_next mostly with NEW noise."""
    den = sample - sigma * velocity
    if sigma_next <= 0:
        return den
    h = math.log((1 - sigma_next) / sigma_next) - math.log((1 - sigma) / sigma)
    out = sigma_next / sigma * math.exp(-h) * sample - (1 - sigma_next) * math.expm1(-2 * h) * den
    return out + noise * sigma_next * math.sqrt(-math.expm1(-2 * h))


def make_turbo_scheduler(sigmas: list[float], sde_from: int | None = None, seed: int = 0, fp32: bool = False):
    """sde_from: first step index (0-based) that uses sde_low_step instead of Euler; None = Euler everywhere.
    fp32: keep the latents in FP32 between the steps like the official Wan code. Diffusers' Euler scheduler casts
    them to the dtype of the model output, so every run before 2026-12-24 rounded the video latents to BF16
    (8 significant bits) after each step, including the last one before the VAE."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    class FixedSigmaEuler(FlowMatchEulerDiscreteScheduler):
        """Euler flow-matching with a fixed sigma list (shift already applied)."""

        def set_timesteps(self, num_inference_steps=None, device=None, **kwargs):
            return super().set_timesteps(sigmas=list(self.fixed_sigmas), device=device)

        def step(self, model_output, timestep, sample, *a, return_dict=True, **k):
            if self.step_index is None:
                self._init_step_index(timestep)
            i = self.step_index
            if fp32:
                model_output = model_output.float()
            if sde_from is None or i < sde_from:
                return super().step(model_output, timestep, sample, *a, return_dict=return_dict, **k)
            import torch

            gen = torch.Generator("cpu").manual_seed(seed + 1000 + i)
            noise = torch.randn(sample.shape, generator=gen, dtype=torch.float32).to(sample.device)
            out = sde_low_step(sample.float(), model_output.float(), float(self.sigmas[i]),
                               float(self.sigmas[i + 1]), noise).to(sample.dtype)
            self._step_index += 1
            return (out,)

    sched = FixedSigmaEuler(num_train_timesteps=1000, shift=1.0)
    sched.fixed_sigmas = sigmas
    return sched


def make_base_scheduler(support: Path, shift: float):
    from diffusers import UniPCMultistepScheduler

    return UniPCMultistepScheduler.from_pretrained(str(support), subfolder="scheduler", flow_shift=shift)


# ------------------------------------------------------------------ models
FP8_STATS = {"on": False, "calls": 0, "bytes": 0}   # counted only with --profile detailed


def set_fp8_matmul(enabled: bool, device=None, audit: bool = False) -> str:
    """Default: dequantize each FP8 weight to BF16 just before its matmul (exact
    checkpoint values, BF16 compute). With enabled=True the activations are also
    cast to FP8 and the matmul runs on FP8 tensor cores (faster, slightly lossy).
    Round V13: the dispatch lives in wan_fp8.py and counts real FP8 GEMMs, BF16 fallbacks and
    their reasons. Returns the effective mode (fp8 | bf16 | bf16-fallback)."""
    import wan_fp8

    return wan_fp8.install("fp8" if enabled else "bf16", device=device, count_bytes=FP8_STATS["on"],
                           audit=audit, log=log)


def _nbytes(t) -> int:
    try:
        from wan_stream import _leaves

        return sum(leaf.numel() * leaf.element_size() for leaf in _leaves(t)[0])
    except Exception:
        return 0


def release_expert(model, mode: str = "gc") -> dict:
    """Free one expert. legacy: close streamer only (pre-V11). gc: same + a full gc pass.
    eager: also drop every parameter/buffer of the module tree, the diffusers hooks that keep CPU
    copies and the chunked-block method cycles, so the ~15 GB of CPU weights are returned at the
    swap even while diffusers' loop still holds a reference to the (now empty) module.

    Found 2026-12-19 in the 832x480x49 logs: RAM stayed at 26.6 GB after "freeing high-noise expert"
    and climbed to 31.3-31.6 of 31.8 GB while the low expert paged in; it dropped only after the last
    step. The pipeline's local `current_model` keeps the high expert alive until step 3 begins, and
    the module graph has reference cycles (block.forward bound methods, diffusers hook registries),
    so plain reference counting never frees it; no full gc ran until the end."""
    import torch

    rec = {"mode": mode}
    streamer = getattr(model, "_nova_streamer", None)
    if streamer is not None:
        try:
            rec["streamer"] = streamer.stats()
        except Exception:
            pass
        streamer.close()
        model._nova_streamer = None
    if mode == "eager":
        try:
            import wan_blocks

            wan_blocks.uninstall(model)
        except Exception:
            pass
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
        freed = 0
        for m in model.modules():
            for store in (m._parameters, m._buffers):
                for name, t in list(store.items()):
                    if t is None:
                        continue
                    freed += _nbytes(t)
                    store[name] = None
            reg = m.__dict__.pop("_diffusers_hook", None)
            if reg is not None:
                for attr in ("hooks", "_hook_order"):
                    obj = getattr(reg, attr, None)
                    if hasattr(obj, "clear"):
                        obj.clear()
            m.__dict__.pop("forward", None)
            m._forward_hooks.clear()
            m._forward_pre_hooks.clear()
        rec["released_bytes"] = freed
        rec["released_gib"] = round(freed / 2**30, 2)
    return rec


def load_expert(path: Path, support: Path, subfolder: str, lora: Path | None, lora_strength: float,
                onload, blocks_per_group: int, pin_all: bool, blocks_cfg=None, weight_stream: str = "diffusers",
                stream_slots: int = 2, resident_blocks: int = 0, telemetry=None, step_cache: str | None = None,
                cancelled=None, fallbacks: list | None = None):
    """Load one FP8 expert from its original file and attach block streaming.

    blocks_cfg (wan_blocks.BlockConfig): install the exact chunked block forward BEFORE any hook.
    weight_stream: "diffusers" (group offloading, default) | "custom" (wan_stream.BlockStreamer).
    step_cache: None | "fbcache:<threshold>" (diffusers First Block Cache, experimental)."""
    import torch
    from diffusers import ComfyQuantizationConfig, WanImageToVideoPipeline, WanTransformer3DModel
    from diffusers.hooks import apply_group_offloading
    from safetensors import safe_open

    log(f"Loading {path.name}")
    t_load = time.perf_counter()
    state = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for key in f.keys():
            if key.startswith(TRANSFORMER_PREFIX):  # skip the embedded VAE copy
                state[key] = f.get_tensor(key)
    model = WanTransformer3DModel.from_single_file(
        state, config=str(support), subfolder=subfolder, local_files_only=True,
        quantization_config=ComfyQuantizationConfig(compute_dtype=torch.bfloat16),
        torch_dtype=torch.bfloat16,
    )
    del state
    gc.collect()
    model.eval().requires_grad_(False)
    if telemetry is not None:
        telemetry.mark(f"{subfolder}_read_and_build", time.perf_counter() - t_load)
    if lora is not None:
        t_attach = time.perf_counter()
        log(f"Attaching {lora.name} at strength {lora_strength}")
        lora_state = WanImageToVideoPipeline.lora_state_dict(str(lora))
        WanImageToVideoPipeline.load_lora_into_transformer(
            lora_state, transformer=model, adapter_name="lightx2v", low_cpu_mem_usage=True)
        model.set_adapters(["lightx2v"], [lora_strength])
        del lora_state
        if telemetry is not None:
            telemetry.mark(f"{subfolder}_lora_attach", time.perf_counter() - t_attach)
    t_lora = time.perf_counter()
    if blocks_cfg is not None:
        import wan_blocks

        n = wan_blocks.install(model, blocks_cfg)
        log(f"Exact chunked block forward installed on {n} blocks (chunk {blocks_cfg.chunk}, "
            f"in place {blocks_cfg.inplace}, RoPE {blocks_cfg.rope_precision})")
    elif telemetry is not None and telemetry.enabled:
        import wan_blocks

        wan_blocks.install_telemetry_only(model, telemetry, cancelled)
    model._nova_streamer = None
    use_custom = weight_stream == "custom" and onload.type == "cuda"
    if weight_stream == "custom" and onload.type != "cuda" and fallbacks is not None:
        fallbacks.append({"what": "weight_stream", "from": "custom", "to": "diffusers", "why": "no CUDA device"})
    if use_custom:
        from wan_stream import BlockStreamer, move_module_tensors

        try:
            move_module_tensors(model, onload, recurse_skip=("blocks",))
            model._nova_streamer = BlockStreamer(model.blocks, onload, slots=stream_slots, resident=resident_blocks,
                                                 telemetry=telemetry, log=log, pin_staging=True)
            mode = f"custom streamer, {stream_slots} slots, {model._nova_streamer.resident} resident"
        except (RuntimeError, ValueError) as error:       # e.g. OOM for arenas, pinned memory refused
            log(f"Custom weight streamer could not start ({type(error).__name__}: {error}); "
                "falling back to diffusers block streaming")
            if fallbacks is not None:
                fallbacks.append({"what": "weight_stream", "from": "custom", "to": "diffusers",
                                  "why": f"{type(error).__name__}: {str(error)[:200]}"})
            if model._nova_streamer is not None:
                model._nova_streamer.close()
            model._nova_streamer = None
            move_module_tensors(model, torch.device("cpu"))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            use_custom = False
    if not use_custom:
        apply_group_offloading(
            model, onload_device=onload, offload_device=torch.device("cpu"), offload_type="block_level",
            num_blocks_per_group=blocks_per_group, use_stream=True, non_blocking=True,
            low_cpu_mem_usage=not pin_all,
        )
        mode = f"diffusers block streaming, {blocks_per_group} block(s) per group"
    if step_cache:
        kind, _, thr = step_cache.partition(":")
        if kind == "fbcache":
            from diffusers import FirstBlockCacheConfig

            model.enable_cache(FirstBlockCacheConfig(threshold=float(thr or 0.05)))
            mode += f", EXPERIMENTAL first-block cache threshold {float(thr or 0.05)}"
        else:
            raise ValueError(f"unknown --step-cache {step_cache}")
    if telemetry is not None:
        telemetry.mark(f"{subfolder}_hooks", time.perf_counter() - t_lora)
    log(f"{path.name} ready ({mode})")
    return model


def free(*objs) -> None:
    import torch

    for o in objs:
        streamer = getattr(o, "_nova_streamer", None)
        if streamer is not None:
            streamer.close()
            o._nova_streamer = None
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def encode_prompts(support: Path, prompt: str, negative: str | None, device, text_encoder=None, tokenizer=None):
    """Encode with umT5-XXL streamed block by block, then free it."""
    import torch
    from diffusers import WanImageToVideoPipeline
    from diffusers.hooks import apply_group_offloading
    from transformers import AutoTokenizer, UMT5EncoderModel

    log("Loading umT5-XXL text encoder")
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(str(support / "tokenizer"))
    if text_encoder is None:
        text_encoder = UMT5EncoderModel.from_pretrained(
            str(support / "text_encoder"), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        if device.type == "cuda":
            apply_group_offloading(text_encoder, onload_device=device, offload_type="block_level",
                                   num_blocks_per_group=4, use_stream=True, low_cpu_mem_usage=True)
    text_encoder.eval().requires_grad_(False)
    pipe = WanImageToVideoPipeline(tokenizer=tokenizer, text_encoder=text_encoder, vae=None, scheduler=None,
                                   transformer=None, transformer_2=None, image_encoder=None, image_processor=None)
    tokens = len(tokenizer(prompt).input_ids)
    if tokens > 512:
        log(f"Prompt is {tokens} tokens; Wan's umT5 encoder reads the first 512, the rest is ignored")
    with torch.inference_mode():
        pos, neg = pipe.encode_prompt(prompt, negative, do_classifier_free_guidance=negative is not None,
                                      max_sequence_length=512, device=device, dtype=torch.bfloat16)
    pos = pos.cpu()
    neg = neg.cpu() if neg is not None else None
    del pipe, text_encoder
    free()
    log("Text encoder freed")
    return pos, neg


def snap(value: int, multiple: int = 16) -> int:
    return max(multiple, int(round(value / multiple)) * multiple)


def fit_image(image, width: int, height: int):
    """Center-crop the first frame to the requested aspect, then resize."""
    from PIL import ImageOps

    return ImageOps.fit(image.convert("RGB"), (width, height), method=3)


# ------------------------------------------------------------------- run
class Cancelled(Exception):
    """Raised between steps (and, with the optimized engine, between transformer blocks)."""


def _out_base(args) -> Path:
    out = Path(args.out) if args.out else OUT_DIR / f"wan-{time.strftime('%Y%m%d-%H%M%S')}-s{args.seed}.mp4"
    return out


def save_video(frames, out: Path, fps: float, encoder: str = "x264", log=log, crf: int | None = None) -> str:
    """x264 (default, unchanged quality: diffusers export_to_video quality 5) or NVENC (opt-in)."""
    import numpy as np
    from diffusers.utils import export_to_video

    if encoder == "nvenc":
        try:
            import imageio

            with imageio.get_writer(str(out), fps=fps, codec="h264_nvenc", quality=None,
                                    output_params=["-preset", "p5", "-cq", "19", "-pix_fmt", "yuv420p"],
                                    macro_block_size=16) as w:
                for f in frames:
                    w.append_data((np.clip(f, 0, 1) * 255).astype(np.uint8) if f.dtype != np.uint8 else f)
            return "nvenc"
        except Exception as error:  # driver/ffmpeg build without NVENC: fall back, never fail the job
            log(f"NVENC export failed ({error}); falling back to x264")
    frames = np.asarray(frames)
    if crf is not None:         # V19.5: the stock "quality 5" is CRF 25, which smears fine texture
        import imageio

        with imageio.get_writer(str(out), fps=fps, codec="libx264", quality=None, macro_block_size=1,
                                output_params=["-crf", str(crf), "-preset", "slow"]) as w:
            for f in frames:
                w.append_data(f if f.dtype == np.uint8 else (np.clip(f, 0, 1) * 255).astype(np.uint8))
        return f"x264 crf {crf}"
    if frames.dtype == np.uint8:
        # V18: frames already converted on the GPU (frames_to_uint8). Same writer and parameters as
        # diffusers.utils.export_to_video (quality 5, bitrate None, macro_block_size 16).
        import imageio

        with imageio.get_writer(str(out), fps=fps, quality=5.0, bitrate=None, macro_block_size=16) as w:
            for f in frames:
                w.append_data(f)
        return "x264"
    export_to_video(list(frames), str(out), fps=fps)
    return "x264"


def frames_to_uint8(video_processor, video):
    """V18: decoded video tensor (B, C, F, H, W) in [-1, 1] -> (F, H, W, C) uint8 numpy, converted on the GPU.

    Bit-identical to postprocess_video(output_type="np") followed by export_to_video's
    (frame * 255).astype(uint8): the same float32 denormalize ((x * 0.5 + 0.5).clamp(0, 1), two separate
    kernels, no FMA), the same IEEE float32 multiply by 255 and the same truncating cast. It moves 1 byte per
    sample to the CPU instead of 4 and skips a float numpy pass over the whole video."""
    import torch

    pt = video_processor.postprocess_video(video.float(), output_type="pt")[0]      # (F, C, H, W), [0, 1]
    u8 = (pt * 255).to(torch.uint8)
    return u8.permute(0, 2, 3, 1).contiguous().cpu().numpy()


def verify_mp4(path: Path) -> dict:
    """V16: 100 % only after the MP4 exists, is not empty and starts with an ISO-BMFF 'ftyp' box."""
    try:
        size = path.stat().st_size
        with open(path, "rb") as fh:
            head = fh.read(12)
    except OSError as error:
        return {"ok": False, "why": f"{type(error).__name__}: {error}"}
    if size < 1024:
        return {"ok": False, "why": f"file too small ({size} bytes)", "bytes": size}
    if head[4:8] != b"ftyp":
        return {"ok": False, "why": "no MP4 'ftyp' header", "bytes": size}
    return {"ok": True, "bytes": size}


def _profile_label(args) -> str:
    sp = str(getattr(args, "speed_profile", "quality"))
    if sp == "auto":
        return "Auto " + str(getattr(args, "quality_pref", "exact")).title()
    return {"quality": "Quality", "balanced": "Balanced", "turbo-fp8": "Turbo FP8"}.get(sp, sp.title())


def _run_info(args) -> dict:
    env = os.environ
    info = {"model": "Wan 2.2 I2V A14B FP8" + (" + LightX2V" if args.lightx2v else ""),
            "profile_label": env.get("NOVA_BENCH_PROFILE") or _profile_label(args),
            "width": snap(args.width), "height": snap(args.height), "frames": ((args.frames - 1) // 4) * 4 + 1,
            "fps": args.fps, "steps": args.steps, "seed": args.seed, "engine_kind": args.engine}
    if env.get("NOVA_BENCH_TOTAL"):
        try:
            info.update(bench_id=env.get("NOVA_BENCH_ID"), bench_index=int(env.get("NOVA_BENCH_INDEX", "0")),
                        bench_total=int(env["NOVA_BENCH_TOTAL"]), bench_label=env.get("NOVA_BENCH_LABEL", ""))
        except ValueError:
            pass
    return info


def _start_console(tel, out: Path, hooks: dict, args):
    """In-process dashboard only for a direct run in an interactive console (not under the bench, which draws
    its own, not under the media controller, not when redirected)."""
    if hooks or getattr(args, "live", "auto") == "off" or not tel.live:
        return None
    try:
        if not sys.stdout.isatty():
            return None
        import wan_console

        if wan_console.detect_mode(sys.stdout) != "fancy":
            return None
        logs = OUT_DIR / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        _LIVE["file"] = open(logs / f"{out.stem}.log", "a", encoding="utf-8")
        con = wan_console.LiveConsole(lambda: (tel.last_hb, None, {"job": out.stem}), interval=0.5).start()
        _LIVE["console"] = con
        con.print_above(f"Full log: {logs / (out.stem + '.log')}")
        return con
    except Exception:
        return None


def _stop_console() -> None:
    con, fh = _LIVE["console"], _LIVE["file"]
    _LIVE["console"] = None
    if con is not None:
        try:
            con.stop(final_draw=True)
        except Exception:
            pass
    _LIVE["file"] = None
    if fh is not None:
        try:
            fh.close()
        except OSError:
            pass


def generate(args, paths: dict | None = None, hooks: dict | None = None) -> Path:
    """hooks (optional): stage(name, detail), progress(step, steps), cancelled() -> bool,
    block(index, blocks) for block-level progress."""
    import numpy as np
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
    from PIL import Image

    import wan_telemetry
    import wan_vram

    hooks = hooks or {}
    optimized = args.engine == "optimized"
    out = _out_base(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    import wan_live

    tel = wan_telemetry.Telemetry(out.with_suffix(""), level=args.profile, heartbeat_s=args.heartbeat_s,
                                  shared_limit_gb=args.shared_limit_gb, on_shared=args.on_shared_memory,
                                  job=hooks.get("job", out.stem), stall_s=args.stall_s, log=log,
                                  run_info=_run_info(args), origin_wall=wan_live.process_created())
    tel.start_heartbeat()
    _start_console(tel, out, hooks, args)
    FP8_STATS.update(on=args.profile == "detailed", calls=0, bytes=0)

    def cancelled():
        return bool(hooks.get("cancelled") and hooks["cancelled"]())

    def stage(name, detail=""):
        tel.progress(stage=name, detail=detail)
        if hooks.get("stage"):
            hooks["stage"](name, detail)
        if cancelled():
            raise Cancelled()

    try:
        result = _generate(args, paths or {}, hooks, tel, stage, cancelled, optimized, out)
        summary = tel.finish(True, meta=_meta(args), result=getattr(tel, "final_result", None))
        _record_history(args, out, summary, ok=True)
        return result
    except BaseException as error:
        stopped = isinstance(error, (Cancelled, KeyboardInterrupt))
        summary = tel.finish(False, error="Cancelled by the user" if stopped else f"{type(error).__name__}: {error}",
                             meta=_meta(args), cancelled=stopped)
        if not stopped:
            _record_history(args, out, summary, ok=False, error=f"{type(error).__name__}: {error}")
        raise
    finally:
        _stop_console()
        _cleanup_gpu(log)


def _stream_totals(streamer_stats, tel) -> dict:
    """V19.1 report fields: total host->device weight transfer and the GPU time spent waiting for weights
    (MEASURED by the streamer's counters/events; empty when the diffusers streamer was used)."""
    out = {}
    try:
        c = getattr(tel, "counters", {}) or {}
        if c.get("h2d_bytes"):
            out["h2d_gib"] = round(c["h2d_bytes"] / 2**30, 2)
        if c.get("h2d_host_ms") is not None:
            out["h2d_host_s"] = round(c["h2d_host_ms"] / 1000, 2)
        for k in ("bubble_ms", "wait_ms", "gpu_wait_ms"):
            if c.get(k) is not None:
                out[k.replace("_ms", "_s")] = round(c[k] / 1000, 2)
        if isinstance(streamer_stats, dict):
            for k in ("staging_copy_ms", "staging_wait_ms"):
                if streamer_stats.get(k) is not None:
                    out[k.replace("_ms", "_s")] = round(streamer_stats[k] / 1000, 2)
    except Exception:
        pass
    return out


def _cleanup_gpu(log=log) -> None:
    """V19.1: return cached VRAM and collect reference cycles after every job, successful or failed (the worker
    process may run another job; a failed job used to leave its allocator cache behind)."""
    try:
        gc.collect()
        if "torch" in sys.modules:
            import torch

            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
    except Exception as error:
        log(f"GPU cleanup skipped ({type(error).__name__}: {error})")


def _meta(args) -> dict:
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
            if k != "prompt" and not k.startswith("_")}


def _record_history(args, out: Path, summary: dict | None, ok: bool, error: str | None = None) -> None:
    """Round V15: append one MEASURED record to outputs\\wan\\perf-history.jsonl (never fails a job)."""
    if getattr(args, "history", "on") != "on":
        return
    try:
        import wan_autotune

        meta_p = out.with_suffix(".json")
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if ok and meta_p.is_file() else _meta(args)
        meta["ok"] = ok
        if summary:
            meta.setdefault("stage_seconds", {k: v.get("host_s") for k, v in (summary.get("stages") or {}).items()})
            meta["peak_rss_gb"] = (summary.get("peaks") or {}).get("rss_gb", meta.get("peak_rss_gb"))
            meta["peak_shared_gb"] = (summary.get("peaks") or {}).get("gpu_shared_gb")
            blocks = summary.get("blocks") or {}
            if blocks.get("bubble_ms"):
                meta["bubble_ms_mean"] = blocks["bubble_ms"].get("mean")
            if blocks.get("gpu_ms"):
                meta["block_ms_mean"] = blocks["gpu_ms"].get("mean")
        rec = wan_autotune.from_meta(meta, source="run")
        rec["job"] = out.stem
        if error:
            rec["error"] = error[:300]
        why = wan_autotune.rejection(rec, wan_autotune.load())
        if why:
            rec["rejected"] = why            # V19.1: never selected again by the auto controller
            log(f"Performance history: this configuration is marked REJECTED ({why})")
        wan_autotune.append(rec)
    except Exception as exc:
        log(f"Performance history not updated ({type(exc).__name__}: {exc})")


class _Eta:
    """Round V15: live remaining-time estimate with an error band (seconds), from MEASURED parts of
    this run (step times, VAE encode time, expert load time) plus history where available."""

    def __init__(self, t_start: float, steps: int, prior: dict | None = None):
        self.t_start = t_start
        self.steps = steps
        self.prior = prior or {}
        self.encode_s = None
        self.load_s = None
        self.decode_hist = self.prior.get("vae_decode_s")

    def decode_estimate(self) -> tuple[float, float]:
        # measured 2026-12-18/19: decode/encode = 1.78 (832x480x49) and 1.63 (720p 81) -> 1.7 +/- 15 %
        if self.decode_hist:
            return self.decode_hist, 0.1 * self.decode_hist
        if self.encode_s:
            d = 1.7 * self.encode_s
            return d, 0.15 * d
        return 0.0, 0.0

    def after_step(self, step_times: list[float], done: int, switched: bool, boundary_step: int | None) -> dict:
        import statistics

        now = time.perf_counter()
        rest_steps = max(self.steps - done, 0)
        recent = step_times[-2:] if len(step_times) >= 2 else step_times
        per = statistics.fmean(recent) if recent else 0.0
        sd = statistics.pstdev(step_times) if len(step_times) > 1 else 0.15 * per
        swap = (self.load_s or 0.0) if (not switched and boundary_step is not None and done < boundary_step) else 0.0
        dec, dec_err = self.decode_estimate()
        rest = per * rest_steps + swap + dec + 2.0
        err = ((sd * rest_steps) ** 2 + dec_err ** 2 + (0.3 * swap) ** 2 + (0.05 * per * rest_steps) ** 2) ** 0.5
        el = now - self.t_start
        return {"eta_s": round(rest, 1), "eta_err_s": round(err, 1),
                "progress_pct": round(100 * el / max(el + rest, 1e-6), 1), "elapsed_s": round(el, 1),
                "eta_basis": "measured steps of this run" + (" + VAE decode from encode time" if dec else "")}


def _gpu_info(device) -> dict:
    import torch

    if device.type != "cuda":
        return {}
    try:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        p = torch.cuda.get_device_properties(idx)
        return {"gpu": p.name, "gpu_cc": list(torch.cuda.get_device_capability(idx)),
                "gpu_total_gb": round(p.total_memory / 2**30, 2)}
    except Exception:
        return {}


def _ram_avail_gb() -> float | None:
    try:
        import psutil

        return psutil.virtual_memory().available / 2**30
    except Exception:
        return None


def _generate(args, paths, hooks, tel, stage, cancelled, optimized, out):
    import numpy as np
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
    from PIL import Image

    import wan_fp8
    import wan_profiles
    import wan_vae
    import wan_vram

    support = Path(paths.get("support", SUPPORT))
    high_path, low_path = Path(paths.get("high", HIGH)), Path(paths.get("low", LOW))
    lora_high = Path(paths.get("lora_high", LORA_HIGH)) if args.lightx2v else None
    lora_low = Path(paths.get("lora_low", LORA_LOW)) if args.lightx2v else None
    t_start = time.perf_counter()
    explicit = getattr(args, "_explicit", set())
    fallbacks: list[dict] = []
    resolved: dict = {}
    records: dict = {"expert_release": [], "residency": [], "vae": []}

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check PyTorch and the NVIDIA driver.")
    cuda = device.type == "cuda"
    torch.manual_seed(args.seed)
    width, height = snap(args.width), snap(args.height)
    frames = ((args.frames - 1) // 4) * 4 + 1  # Wan needs 4k+1 frames
    output_frames = frames
    if args.interpolate > 1:
        import wan_interpolation
        from wan_highres import native_frames
        wan_interpolation.runtime()
        frames = native_frames(output_frames, args.interpolate)
        log(f"RIFE {args.interpolate}x: {frames} native -> {output_frames} output at {args.fps} FPS")
    with tel.stage("image_preprocess", gpu=False):
        if args.image_fit == "legacy":
            image = fit_image(Image.open(args.image), width, height)
        else:
            import wan_quality

            image, width, height, note = wan_quality.fit_image(Image.open(args.image), width, height, args.image_fit)
            if note:
                log(f"Input picture: {note}")
    log(f"{width}x{height}, {frames} frames, seed {args.seed}, engine {args.engine}, profile {args.speed_profile}, "
        f"{'LightX2V ' + str(args.steps) + ' steps' if args.lightx2v else 'base ' + str(args.steps) + ' steps'}")
    gpu = _gpu_info(device)

    # 0. VRAM budget, hard cap and preflight (no model loaded yet)
    budget = None
    plan_ = None
    gov = None
    if cuda:
        gov = wan_vram.VramGovernor(cap_gb=args.vram_cap, margin_gb=args.vram_margin, hard_cap=args.hard_cap,
                                    log=log)
        budget = gov.setup(device)
    # V17: adaptive memory manager (measures; never closes apps or touches pagefile/driver/registry)
    import wan_memory

    mm = wan_memory.MemoryManager(device if cuda else None, budget, log=log, tel=tel, guard=args.memory_guard)
    initial_shared = mm.gpu().get("own_shared_gb") if cuda else None
    ram0 = mm.ram()
    records["ram_avail_start_gb"] = ram0.get("ram_avail_gb")
    if cuda:
        mm.report_consumers()
    mm.preflight("start", need_ram_gb=wan_memory.EXPERT_RAM_GB)
    phys0 = mm.physical_budget() if cuda else None
    if cuda and args.physical_cap == "on" and phys0 is not None and budget is not None and phys0 < budget:
        budget = gov.tighten(phys0, device=device)
        mm.budget = budget
        records["physical_cap_gb"] = round(budget, 2)

    # V15: auto performance controller (explicit flags win; exact unless --quality-pref says otherwise)
    autotune_rec = None
    history = []
    if args.speed_profile in ("auto","v19.2-auto") and optimized:
        import wan_attention
        import wan_autotune

        history = wan_autotune.load() if args.history == "on" else []
        caps = wan_attention.probe(device) if cuda else {}
        autotune_rec = wan_autotune.recommend(width, height, frames, args.steps, args.quality_pref,
                                              budget_gb=budget, ram_avail_gb=_ram_avail_gb(),
                                              cc=tuple(gpu["gpu_cc"]) if gpu.get("gpu_cc") else None, caps=caps,
                                              history=history, cuda=cuda, phys_budget_gb=phys0)
        wan_autotune.apply_to_args(args, autotune_rec, explicit, log)
        if autotune_rec.get("resident_target"):
            log(f"Residency (V17.1): target {autotune_rec['resident_target']} resident block(s) from the MEASURED "
                "denoise peak; promoted after step 1 by the adaptive rebalancer (VAE parked by then)")
    elif args.history == "on" and optimized:
        try:
            import wan_autotune

            history = wan_autotune.load()
        except Exception:
            history = []

    # V13: matmul precision (counts real FP8 GEMMs and every BF16 fallback with its reason)
    fp8_mode = set_fp8_matmul(args.fp8_matmul, device=device if cuda else None, audit=args.fp8_audit)
    resolved["fp8_matmul"] = fp8_mode == "fp8"
    if fp8_mode == "fp8" and args.fp8_amax == "fast":
        import wan_fp8

        resolved["fp8_fast_amax"] = wan_fp8.install_fast_amax(log)
    if args.fp8_matmul and fp8_mode != "fp8":
        fallbacks.append({"what": "fp8_matmul", "from": "fp8", "to": "bf16", "why": fp8_mode})

    # chunk + residency plan
    weight_stream = args.weight_stream if optimized else "diffusers"
    resident = 0
    slots = args.stream_slots
    if args.triple_buffer:
        slots = max(slots, 3)
    if cuda and optimized and args.chunk == "auto-safe":
        # V19.5: the largest chunk that leaves 0.6 GiB of the budget unused (allocator fragmentation is what
        # pushed the 65-frame run into shared memory); the maths is identical for every chunk
        for room in ((min(budget - 0.6, 4.5),) if args.cond_encode == "fixed" else ()) + (budget - 0.6,):
            # Second pass: first try a room that does not depend on the other programs, because another chunk size
            # rounds differently and gives the same seed a slightly different video.
            safe = wan_vram.plan(width, height, frames, max(room, 1.0), chunk="auto",
                                 inplace=not args.step_cache, stream_slots=slots, resident_blocks=0,
                                 candidates=(10800, 8192, 6144, 4096, 3072, 2048, 1024))
            if safe.fits:
                break
        args.chunk = str(safe.chunk) if safe.fits and safe.chunk else "auto"
    if cuda:
        chunk = None if not optimized else ("auto" if args.chunk in ("auto", "auto-max") else
                                            (None if args.chunk in ("off", "0") else int(args.chunk)))
        cand = ((49152, 32768, 24576) if args.chunk == "auto-max" else ()) + (16384, 12288, 8192, 6144, 4096,
                                                                              3072, 2048, 1024)
        plan_ = wan_vram.plan(width, height, frames, budget, chunk=chunk if optimized else None,
                              inplace=not args.step_cache, stream_slots=slots, resident_blocks=0, candidates=cand)
        if weight_stream == "custom" and optimized and args.residency != "off":
            import wan_residency

            block_gb = (wan_vram.BLOCK_BYTES_FP8 + wan_vram.LORA_BLOCK_BYTES) / 2**30
            if str(args.resident_blocks) == "auto":
                rp = wan_residency.plan_residency(budget, block_gb, 40,
                                                  activation_gb=1.3 * max(plan_.est_peak_gb - plan_.weights_gb, 0.25),
                                                  slots=slots, triple_buffer=args.triple_buffer)
                resident, slots = rp.resident, rp.slots
                records["residency"].append({"plan": rp.as_dict()})
                log(f"Residency plan: {rp.resident} resident block(s), {rp.slots} slots, prefetch {rp.prefetch} "
                    f"(spare {rp.spare_gb} GiB; ESTIMATE{'; ' + '; '.join(rp.reasons) if rp.reasons else ''})")
            else:
                resident = int(args.resident_blocks)
            plan_ = wan_vram.plan(width, height, frames, budget, chunk=plan_.chunk, inplace=not args.step_cache,
                                  stream_slots=slots, resident_blocks=resident, candidates=cand)
            if not plan_.fits and resident:
                log(f"Residency: {resident} resident blocks do not fit the plan; using 0")
                resident = 0
                plan_ = wan_vram.plan(width, height, frames, budget, chunk=chunk if optimized else None,
                                      inplace=not args.step_cache, stream_slots=slots, resident_blocks=0,
                                      candidates=cand)
        tel.write({"type": "vram_plan", **plan_.as_dict()})
        log(f"VRAM plan: {plan_.tokens} tokens, chunk {plan_.chunk}, est. peak {plan_.est_peak_gb} GiB "
            f"(stock block ~{plan_.baseline_peak_gb} GiB), budget {budget:.2f} GiB (estimates, not measurements)")
        for note in plan_.notes:
            log(f"VRAM plan note: {note}")
        if optimized:
            gov.require(plan_)
        elif not plan_.fits and not args.force:
            raise wan_vram.InsufficientVram(
                f"baseline engine at {width}x{height}x{frames} needs ~{plan_.baseline_peak_gb} GiB > budget "
                f"{budget:.2f} GiB; this is the configuration that oversubscribed VRAM in job 1218-102400-e7f3. "
                "Use --engine optimized, or --force to try anyway (the hard cap turns it into an OOM error).")
    resolved.update(weight_stream=weight_stream, stream_slots=slots, resident_blocks=resident,
                    chunk=plan_.chunk if plan_ else None)

    blocks_cfg = None
    attention = None
    temporal = None
    if optimized:
        import wan_attention
        import wan_blocks

        if (cuda and args.speed_profile in ("v19.2-native","v19.2-highres") and args.history=="on"
                and args.temporal=="dense" and "attention" not in explicit):
            from wan_highres import choose_backend
            tables = sorted((OUT_DIR/"attention").glob("*.json"),reverse=True)
            q_size = min(plan_.tokens,plan_.chunk or plan_.tokens)
            if args.speed_profile=="v19.2-highres" and "chunk" not in explicit:
                q_size = min(16384,q_size)
            for table in tables[:10]:
                try:
                    choice = choose_backend(json.loads(table.read_text(encoding="utf-8")),plan_.tokens,
                                            q_size,gpu.get("gpu"),str(torch.__version__))
                except (ValueError,TypeError,AttributeError,OSError):
                    continue
                if choice:
                    args.attention = choice
                    log(f"Attention: selected {choice} from {table.name} at {q_size} x {plan_.tokens}")
                break
        attention = wan_attention.Attention(args.attention, args.allow_approximate, log=log,
                                            fallback=args.attention_fallback,
                                            dense_layers=wan_attention.parse_index_list(args.dense_layers),
                                            dense_steps=wan_attention.parse_index_list(args.dense_steps),
                                            cross_dense={"dense": True, "same": False}.get(args.cross_attention),
                                            audit=args.attention_audit)
        if cuda:
            attention.setup(device)
        if attention.stats.get("setup_fallback"):
            fallbacks.append({"what": "attention", "from": args.attention, "to": attention.mode,
                              "why": attention.stats["setup_fallback"]})
        resolved["attention"] = attention.resolved
        blocks_cfg = wan_blocks.BlockConfig(chunk=plan_.chunk if plan_ else None, inplace=not args.step_cache,
                                            rope_precision=args.rope_precision, attention=attention,
                                            telemetry=tel, cancelled=cancelled)
        blocks_cfg.reuse_kv = args.speed_profile.startswith(("v19.2","v19.3","v19.4","v19.5"))
        if args.speed_profile == "v19.2-highres" and "chunk" not in explicit:
            blocks_cfg.chunk = min(blocks_cfg.chunk or 16384,16384)
        if args.temporal != "dense":
            log("WARNING: temporal sparse attention can replace the person or object between two frames "
                "(measured 2026-12-20/21); use --temporal dense for quality")
            from wan_highres import Temporal
            plane = (width//16)*(height//16)
            temporal = Temporal(args.temporal, plane, args.density, log, args.dense_every)
            blocks_cfg.temporal = temporal
            # Keep each query group local and inside the planned memory cap.
            cap = blocks_cfg.chunk or plane
            blocks_cfg.chunk = min(cap, plane*max(1,min(3,cap//plane)))
            # Packed anchor + local KV requires two extra BF16 buffers.
            # When they would consume the margin, use contiguous views only.
            if plan_ and args.temporal == "sparse":
                selected = min(plan_.tokens, plane*math.ceil(
                    ((frames-1)//4+1)*max(args.density,args.low_density or 0)))
                packed = selected*wan_vram.DIM*4
                active = wan_vram.block_activation_bytes(plan_.tokens,blocks_cfg.chunk,not args.step_cache)
                if (active+packed)/2**30 + plan_.weights_gb + .35 > budget:
                    log("Sparse anchor packing exceeds headroom; using contiguous temporal windows")
                    temporal.mode = temporal.stats["mode"] = "window"
                    fallbacks.append(dict(what="temporal",why="KV packing headroom",to="window"))
        resolved["chunk"] = blocks_cfg.chunk
    guard = None
    if args.denoise_guard == "on" and cuda and optimized:
        import wan_quality

        guard = wan_quality.DenoiseGuard(
            gov, budget, lambda c: wan_vram.plan(width, height, frames, budget, chunk=c, inplace=not args.step_cache,
                                                 stream_slots=slots, resident_blocks=resident).est_peak_gb,
            blocks_cfg, device, physical=mm.physical_budget, log=log, fallbacks=fallbacks)
        blocks_cfg.on_block = guard.on_block
    optimizations = wan_profiles.active_optimizations(args, resolved)
    if temporal:
        optimizations.append(f"{args.temporal} target {args.density:.0%}, dense every {args.dense_every}")
    if args.interpolate > 1:
        optimizations.append(f"RIFE {frames}->{output_frames}")
    if guard is not None:
        optimizations.append("denoise memory guard (exact)")
    tel.progress(native_frames=frames, output_frames=output_frames, vae_dtype=args.vae_dtype)
    tel.progress(profile=args.speed_profile, optimizations=optimizations,
                 approximate=bool(temporal or args.interpolate > 1 or resolved.get("fp8_matmul") or args.attention in ("sage", "hybrid") or args.vae_dtype != "fp32"))
    log("Active: " + "; ".join(optimizations))
    eta = None
    if args.history == "on" and optimized:
        try:
            import wan_autotune

            est = wan_autotune.estimate_time(width, height, frames, args.steps, history)
            if est.get("seconds"):
                log(f"Time estimate: {est['seconds'] / 60:.1f} +/- {est['err_s'] / 60:.1f} min ({est['basis']})")
        except Exception as error:
            log(f"Time estimate unavailable ({error})")

    # 1. text
    stage("text_encoder", "umT5-XXL")
    cfg = args.cfg > 1.0
    with tel.stage("text_encoder"):
        pos, neg = _encode_text(args, support, device, cfg, paths, tel)

    # 2. schedule and boundary
    boundary_step = None
    if args.lightx2v:
        if args.sigma_schedule == "distill":
            import wan_quality

            sigmas = wan_quality.distill_sigmas(args.steps, args.shift)
        else:
            sigmas = comfy_beta_sigmas(args.steps, args.shift)
        steps = len(sigmas)
        switch = min(max(args.switch_step, 1), steps)
        scheduler = make_turbo_scheduler(sigmas, switch if args.low_sampler == "sde" else None, args.seed,
                                         fp32=args.latent_precision == "fp32")
        boundary_step = switch
        ts = [s * 1000 for s in sigmas]
        boundary = (ts[switch - 1] + ts[switch]) / 2000 if switch < steps else 0.0
        log(f"Sigmas {[round(s, 4) for s in sigmas]}: high expert steps 1-{switch}, low expert steps {switch + 1}-{steps}")
    else:
        scheduler = make_base_scheduler(support, args.shift)
        steps, boundary = args.steps, args.boundary
    eta = _Eta(t_start, steps)
    try:
        import wan_autotune

        pri = wan_autotune.stage_priors(width, height, frames, steps, history if args.history == "on" else [])
        tel.set_priors(pri["priors"], steps, boundary_step if boundary_step else max(steps // 2, 1),
                       basis=pri["basis"], spread=pri["spread"])
    except Exception as error:
        log(f"Stage-time priors unavailable ({type(error).__name__}: {error}); ETA from live measurements only")

    tel.progress(stage="vae_load", detail="Wan 2.1 VAE")        # lifecycle: LOADING_VAE comes first
    if hooks.get("stage"):
        hooks["stage"]("load_high", high_path.name)
    if cancelled():
        raise Cancelled()
    # 3. VAE (encodes the conditioning video on the GPU, then is parked in RAM)
    with tel.stage("vae_load", gpu=False):
        vae = paths.get("vae") or AutoencoderKLWan.from_pretrained(str(support), subfolder="vae",
                                                                    torch_dtype=torch.float32)
        vae.enable_tiling()
        if args.vae_dtype != "fp32" or args.vae_channels_last:
            wan_vae.set_dtype(vae, args.vae_dtype, args.vae_channels_last)
        vae.to(device)
    vae_progress = wan_vae.Progress(vae, report=(lambda kind, d, t, e: hooks["vae_progress"](kind, d, t, e))
                                    if hooks.get("vae_progress") else None, tel=tel)

    def vae_budget():
        if not cuda or budget is None:
            return 4.0
        # V17/V18: never plan VAE tiles beyond what is PHYSICALLY free (other processes' VRAM excluded):
        # the 2026-12-20 01:03 run spilled ~1.5 GiB of VAE working set into shared memory over PCIe
        phys = mm.physical_budget() if args.memory_aware_vae == "on" else None
        b = wan_memory.vae_budget(budget, torch.cuda.memory_allocated(device) / 2**30, phys)
        if phys is not None and phys < budget - 0.5:
            log(f"VAE tile budget {b:.2f} GiB (physical VRAM limit {phys:.2f} GiB: other processes hold VRAM)")
        return b

    def select_vae(kind, b):
        if kind == "encode" and args.cond_encode == "fixed":
            return wan_vae.conditioning_plan(width, height, args.vae_dtype)
        if args.speed_profile.startswith(("v19.2","v19.3","v19.4","v19.5")) and args.vae_tiling == "measured":
            return wan_vae.history_plan(width,height,frames,b,args.vae_dtype,kind,history,gpu.get("gpu"))
        return wan_vae.tile_plan(width,height,args.vae_tiling,b,args.vae_dtype,kind=kind)

    vstate = {"parked": False}
    original_encode = vae.encode

    def encode_adaptive(*a, plan=None, **k):
        def run():
            return original_encode(*a, **k)

        if plan is None:
            b = vae_budget()
            plan = (select_vae("encode",b), b)
        res, rec = wan_vae.run_adaptive(vae, run, width, height, frames, "encode", args.vae_tiling,
                                        plan[1], args.vae_dtype, vae_progress, log, first_plan=plan[0])
        if args.vae_dtype != "fp32" and hasattr(res, "latent_dist") and not wan_vae.finite(res.latent_dist.mode()):
            log(f"VAE encode in {args.vae_dtype} produced NaN/Inf; recomputing in FP32")
            fallbacks.append({"what": "vae_encode", "from": args.vae_dtype, "to": "fp32", "why": "NaN/Inf"})
            wan_vae.set_dtype(vae, "fp32")
            a = tuple(x.float() if torch.is_tensor(x) else x for x in a)
            res, rec2 = wan_vae.run_adaptive(vae, lambda: original_encode(*a, **k), width, height, frames, "encode",
                                             args.vae_tiling, vae_budget(), "fp32", vae_progress, log)
            rec["fp32_retry"] = rec2
            wan_vae.set_dtype(vae, args.vae_dtype)
        records["vae"].append(rec)
        return res

    # V19.1: persistent conditioning-latent cache (bit-identical hits only; see wan_condcache.py)
    import wan_condcache

    ccache = wan_condcache.CondCache(enabled=args.cond_cache == "on" and optimized, max_entries=args.cond_cache_size,
                                     log=log)
    records["cond_cache"] = ccache.stats
    vae_id = wan_condcache.vae_identity(support) if ccache.enabled else ""

    def encode_cached(*a, **k):
        x = a[0] if a else k.get("x")
        if not ccache.enabled or x is None or not torch.is_tensor(x) or k.get("return_dict") is False:
            return encode_adaptive(*a, **k)
        t_hash = time.perf_counter()
        try:
            b = vae_budget()
            plan = select_vae("encode",b)
            key = wan_condcache.make_key(wan_condcache.tensor_digest(x), vae_id, args.vae_dtype, plan.as_dict())
        except Exception as error:
            log(f"Conditioning cache unavailable ({type(error).__name__}: {error})")
            return encode_adaptive(*a, **k)
        ccache.stats["hash_s"] += time.perf_counter() - t_hash
        hit = ccache.get(key)
        if hit is not None:
            from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
            from diffusers.models.modeling_outputs import AutoencoderKLOutput

            params = hit[0].to(device=x.device)
            log(f"Conditioning latents: cache HIT ({key[:12]}; VAE encode skipped, ~{hit[1].get('encode_s', '?')} s "
                f"saved, hash {time.perf_counter() - t_hash:.2f} s)")
            tel.progress(cache={"text": tel.state.get("cache", {}).get("text"), "cond": "hit"})
            return AutoencoderKLOutput(latent_dist=DiagonalGaussianDistribution(params))
        t_enc = time.perf_counter()
        res = encode_adaptive(*a, plan=(plan, b), **k)
        rec = records["vae"][-1] if records["vae"] else {}
        clean = len(rec.get("attempts") or []) == 1 and not rec.get("fp32_retry")
        if clean and hasattr(res, "latent_dist"):
            ccache.put(key, res.latent_dist.parameters, {"encode_s": round(time.perf_counter() - t_enc, 2),
                                                         "plan": plan.as_dict(), "width": width, "height": height,
                                                         "frames": frames, "vae_dtype": args.vae_dtype})
        log(f"Conditioning latents: cache MISS ({key[:12]}){'; stored' if clean else '; not stored (fallback used)'}")
        tel.progress(cache={"text": tel.state.get("cache", {}).get("text"), "cond": "miss"})
        return res

    if optimized and args.vae_release == "early":
        def encode_then_park(*a, **k):
            with tel.stage("vae_encode") as st:
                result = encode_cached(*a, **k)
                if result is not None and hasattr(result, "latent_dist"):
                    dist = result.latent_dist
                    dist.mode()                  # materialise on the GPU before the VAE leaves
            eta.encode_s = round(st.t1 - st.t0, 2) if st.t1 else None
            if not vstate["parked"] and cuda:
                vae.to("cpu")
                torch.cuda.empty_cache()
                vstate["parked"] = True
                log("VAE parked in RAM right after encoding the conditioning frames")
            return result

        vae.encode = encode_then_park
    else:
        def encode_timed(*a, **k):
            with tel.stage("vae_encode") as st:
                result = encode_cached(*a, **k) if optimized else original_encode(*a, **k)
            eta.encode_s = round(st.t1 - st.t0, 2) if st.t1 else None
            return result

        vae.encode = encode_timed

    common = dict(onload=device, blocks_per_group=args.blocks_per_group, pin_all=args.pin_all,
                  blocks_cfg=blocks_cfg, weight_stream=weight_stream, stream_slots=slots, resident_blocks=resident,
                  telemetry=tel, step_cache=args.step_cache, cancelled=cancelled, fallbacks=fallbacks)
    t_load = time.perf_counter()
    tel.progress(stage="load_high", detail=high_path.name)
    mm.preflight("LOADING_HIGH_EXPERT", need_ram_gb=wan_memory.EXPERT_RAM_GB)
    with tel.stage("load_high", gpu=False):
        high = load_expert(high_path, support, "transformer", lora_high, args.lora_strength, **common)
        if guard is not None:
            guard.wrap(high)
    eta.load_s = time.perf_counter() - t_load
    if cuda:
        mm.baseline_shared()          # pinned staging + CUDA host allocations: not spill
    tel.progress(shared_baseline_gb=mm.shared_baseline)
    if weight_stream == "custom" and getattr(high, "_nova_streamer", None) is None:
        weight_stream = resolved["weight_stream"] = "diffusers"
    pipe = WanImageToVideoPipeline(tokenizer=None, text_encoder=None, vae=vae, scheduler=scheduler,
                                   transformer=high, transformer_2=None, image_encoder=None,
                                   image_processor=None, boundary_ratio=boundary)
    original_pre = pipe.video_processor.preprocess

    def preprocess_timed(*a, **k):
        with tel.stage("image_to_tensor", gpu=False):
            return original_pre(*a, **k)

    pipe.video_processor.preprocess = preprocess_timed

    def make_rebalancer(model):
        st = getattr(model, "_nova_streamer", None)
        if st is None or args.residency != "adaptive" or not cuda:
            return None
        import wan_residency

        return wan_residency.Rebalancer(st, budget, log=log, memory=mm, mode=args.residency_model, max_resident=1 if args.residency_model == "v2" else None)

    reb = {"r": make_rebalancer(high)}
    del high
    state = {"switched": False, "t0": time.perf_counter(), "first_step": None, "open": False, "gc_low": False,
             "pre_peak": None}
    if cuda:
        mm.preflight("VAE_ENCODING", trim=True)
    if args.live != "off" and _LIVE["console"] is not None:
        try:
            pipe.set_progress_bar_config(disable=True)      # tqdm would tear the in-place dashboard
        except Exception:
            pass
    stage("denoise", "high-noise expert")

    def step_pre(module, args_, kwargs=None):
        if not state["open"]:
            i = len(state.setdefault("done", []))
            if i == 0 and cuda:
                # V12: measure the denoise peak without the VAE-encode peak (overall peak kept for the meta)
                state["pre_peak"] = (torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device))
                torch.cuda.reset_peak_memory_stats(device)
            if state["switched"] and not state["gc_low"] and args.expert_release != "legacy":
                # diffusers' loop has just re-pointed `current_model` to the low expert: whatever is left of the
                # high expert is now unreachable except through reference cycles -> collect it before the low
                # expert's weights page in (this is where RAM used to reach 31.3-31.6 of 31.8 GB).
                state["gc_low"] = True
                before = _ram_avail_gb()
                t0 = time.perf_counter()
                gc.collect()
                after = _ram_avail_gb()
                records["expert_release"].append({"when": "first low step", "gc_s": round(time.perf_counter() - t0, 2),
                                                  "ram_avail_gain_gb": round((after or 0) - (before or 0), 2)})
            if guard is not None:
                guard.before_step()
            if attention is not None:
                attention.step = i + 1
            tel.step_begin(i + 1, steps, "low" if state["switched"] else "high")
            state["open"] = True

    hook_handles = []

    def watch(model):
        hook_handles.append(model.register_forward_pre_hook(step_pre))

    watch(pipe.transformer)

    def on_step_end(p, i, t, kwargs):
        rec = tel.step_end()
        if temporal:
            if temporal.disabled and not any(r.get("what")=="temporal" for r in fallbacks):
                fallbacks.append(dict(what="temporal",why=temporal.stats["fallback"],to="dense"))
            pairs = temporal.stats
            tel.progress(actual_density=pairs["selected_pairs"]/max(1,pairs["full_pairs"]))
            if torch.is_tensor(kwargs.get("latents")) and not wan_vae.finite(kwargs["latents"]):
                raise ValueError("Nonfinite sparse latents. Retry with v19.2-native.")
        if args.speed_profile.startswith("v19.5") and torch.is_tensor(kwargs.get("latents")) and \
                not wan_vae.finite(kwargs["latents"]):
            raise ValueError(f"Step {i + 1} produced NaN/Inf latents; retry with the v19.5-quality profile")
        state["open"] = False
        state.setdefault("done", []).append(i)
        if state["first_step"] is None:
            state["first_step"] = time.perf_counter() - t_start
            tel.mark("time_to_first_step", state["first_step"])
        log(f"Step {i + 1}/{len(p.scheduler.timesteps)} done (t={float(t):.1f}, "
            f"{time.perf_counter() - state['t0']:.0f} s; this step {rec['host_s'] if rec else '?'} s)")
        if hooks.get("progress"):
            hooks["progress"](i + 1, len(p.scheduler.timesteps))
        if cancelled():
            raise Cancelled()
        if not vstate["parked"]:
            p.vae.to("cpu")
            free()
            vstate["parked"] = True
        nxt = i + 1
        boundary_next = (not state["switched"] and nxt < len(p.scheduler.timesteps)
                         and float(p.scheduler.timesteps[nxt]) < boundary * 1000)
        if args.expert_prefetch == "on" and not state["switched"] and not boundary_next and "pf" not in state:
            import wan_prefetch          # V19.1 EXPERIMENTAL: only with RAM headroom; stops itself under pressure

            state["pf"] = wan_prefetch.Prefetcher([low_path], log=log)
            state["pf"].start()
        if reb["r"] is not None and nxt < len(p.scheduler.timesteps) and not boundary_next:
            try:
                reb["r"].after_step()
            except Exception as error:          # never fail a job because of an optimisation
                log(f"Residency rebalance skipped ({type(error).__name__}: {error})")
                reb["r"].enabled = False
        e = tel.eta_snapshot()
        if e.get("remaining_s") is not None:
            log(f"ETA {e['remaining_s'] / 60:.1f} +/- {(e.get('err_s') or 0) / 60:.1f} min "
                f"({e.get('progress_pct')} % done; {e.get('confidence')}; {e.get('basis')})")
        else:
            log(f"ETA: estimating ({e.get('basis')})")
        if boundary_next:
            log("Boundary reached: freeing high-noise expert")
            if state.get("pf") is not None:
                records["expert_prefetch"] = state["pf"].stop()
                log(f"Expert prefetch: {records['expert_prefetch']}")
            stage("load_low", low_path.name)
            with tel.stage("swap_experts", gpu=False):
                old = p.transformer
                p.transformer = None
                inherit = 0
                if reb["r"] is not None:
                    records["residency"].append({"expert": "high", "steps": list(reb["r"].history)})
                    inherit = getattr(reb["r"].s, "resident", 0) or 0
                reb["r"] = None
                ram0 = _ram_avail_gb()
                rel = release_expert(old, args.expert_release) if args.expert_release != "legacy" else None
                if rel is None:
                    free(old)
                del old
                free()
                ram1 = _ram_avail_gb()
                if rel is not None:
                    rel["ram_avail_gain_gb"] = round((ram1 or 0) - (ram0 or 0), 2)
                    records["expert_release"].append({"when": "boundary", **rel})
                    log(f"High expert released ({args.expert_release}): RAM available +{rel['ram_avail_gain_gb']} GB"
                        + (f", {rel.get('released_gib')} GiB of tensors dropped" if "released_gib" in rel else ""))
                mm.preflight("LOADING_LOW_EXPERT", need_ram_gb=wan_memory.EXPERT_RAM_GB)
                with tel.stage("load_low", gpu=False):
                    p.transformer_2 = load_expert(low_path, support, "transformer_2", lora_low, args.lora_strength,
                                                  **common)
                    if guard is not None:
                        guard.wrap(p.transformer_2)
                reb["r"] = make_rebalancer(p.transformer_2)
                st2 = getattr(p.transformer_2, "_nova_streamer", None)
                if inherit:
                    log("Residency: low expert starts with zero resident blocks; its own measured peak is required")
            watch(p.transformer_2)
            state["switched"] = True
            if temporal and args.low_density is not None:
                temporal.density = args.low_density
                temporal.stats["low_target"] = args.low_density
            stage("denoise", "low-noise expert")
        return {}

    generator = torch.Generator("cpu").manual_seed(args.seed)
    with tel.stage("denoise_total"):
        with torch.inference_mode():
            latents = pipe(
                image=image, prompt=None, prompt_embeds=pos.to(device),
                negative_prompt_embeds=neg.to(device) if neg is not None else None,
                height=height, width=width, num_frames=frames, num_inference_steps=steps,
                guidance_scale=args.cfg, guidance_scale_2=args.cfg2 if args.cfg2 is not None else args.cfg,
                generator=generator, output_type="latent", callback_on_step_end=on_step_end,
            ).frames
    for h in hook_handles:
        h.remove()
    if guard is not None:
        guard.restore()
        records["denoise_guard"] = guard.stats
    if not state["switched"] and boundary > 0:
        log("Warning: the low-noise expert was never used (boundary not reached)")
    if cuda:
        records["peak_denoise_alloc_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
        records["peak_denoise_reserved_gb"] = round(torch.cuda.max_memory_reserved(device) / 2**30, 2)
    log("Denoising done, freeing experts" + (f" (MEASURED denoise peak {records['peak_denoise_alloc_gb']} GiB "
                                              f"allocated, {records['peak_denoise_reserved_gb']} reserved)"
                                              if cuda else ""))
    streamer_stats = {}
    with tel.stage("free_experts", gpu=False):
        old_high, old_low = pipe.transformer, pipe.transformer_2
        pipe.transformer = None
        pipe.transformer_2 = None
        if reb["r"] is not None:
            records["residency"].append({"expert": "low", "steps": list(reb["r"].history)})
        for name, m in (("high", old_high), ("low", old_low)):
            st = getattr(m, "_nova_streamer", None) if m is not None else None
            if st is not None:
                streamer_stats[name] = st.stats()
        if args.expert_release == "eager":
            for m in (old_high, old_low):
                if m is not None:
                    release_expert(m, "eager")
        free(old_high, old_low)
        del old_high, old_low
        # Loop variables and the rebalancer can keep the streamer alive.
        st = None
        m = None
        reb["r"] = None
        free()
    if args.save_latents:
        torch.save(latents.detach().float().cpu(), args.save_latents)
        log(f"Latents saved to {args.save_latents}")

    # 4. decode
    stage("decode", "Wan 2.1 VAE, tiled")
    if cuda:
        mm.preflight("VAE_DECODING", trim=True)
    vae.encode = original_encode
    with tel.stage("vae_decode"):
        vae.to(device)
        with torch.inference_mode():
            lat = latents.to(device=device, dtype=vae.dtype)
            mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(lat)
            std = torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(lat)
            z = lat * std + mean

            def run_decode():
                return vae.decode(z, return_dict=False)[0]

            if optimized:
                b = vae_budget()
                video, rec = wan_vae.run_adaptive(vae, run_decode, width, height, frames, "decode", args.vae_tiling,
                                                  b, args.vae_dtype, vae_progress, log, first_plan=select_vae("decode",b))
                if args.vae_dtype != "fp32" and not wan_vae.finite(video):
                    log(f"VAE decode in {args.vae_dtype} produced NaN/Inf; recomputing in FP32")
                    fallbacks.append({"what": "vae_decode", "from": args.vae_dtype, "to": "fp32", "why": "NaN/Inf"})
                    wan_vae.set_dtype(vae, "fp32")
                    z = (latents.to(device=device, dtype=torch.float32) * std.float() + mean.float())
                    video, rec2 = wan_vae.run_adaptive(vae, run_decode, width, height, frames, "decode",
                                                       args.vae_tiling, vae_budget(), "fp32", vae_progress, log)
                    rec["fp32_retry"] = rec2
                records["vae"].append(rec)
            else:
                video = run_decode()
            conv = None
            if args.frame_convert == "gpu":
                try:
                    if args.speed_profile.startswith(("v19.2","v19.3","v19.4","v19.5")) and video.shape[2] > 8:
                        # Keep fp32 denormalization temporaries bounded on large outputs.
                        conv = np.empty((frames,height,width,3), dtype=np.uint8)
                        for start in range(0,frames,8):
                            conv[start:start+8] = frames_to_uint8(pipe.video_processor, video[:,:,start:start+8])
                    else:
                        conv = frames_to_uint8(pipe.video_processor, video)
                except Exception as error:      # never fail a job over the faster conversion
                    log(f"GPU frame conversion failed ({type(error).__name__}: {error}); using the standard path")
                    conv = None
            video = conv if conv is not None else \
                pipe.video_processor.postprocess_video(video.float(), output_type="np")[0]
        vae.to("cpu")
        free()
    vae_progress.close()
    if args.interpolate > 1:
        del lat, z, latents, pipe
        free()
        if video.dtype != np.uint8:
            video = (np.clip(video,0,1)*255).astype(np.uint8)
        if len(video) != frames:
            raise RuntimeError("Unexpected native frame count")
        if args.save_native == "on":
            native = out.with_name(out.stem + ".native.mp4")
            with tel.stage("native_mp4", gpu=False):
                save_video(video, native, args.fps / args.interpolate, "x264", crf=args.video_crf)
            records["native_video"] = str(native)
            log(f"Native frames before interpolation: {native.name} ({frames} frames)")
        started = time.perf_counter()
        def pair_done(i):
            eta_s = (time.perf_counter()-started)*(frames-1-i)/i
            stage("interpolate", f"RIFE {i}/{frames-1} pairs, ETA {eta_s:.0f}s")
            tel.progress(rife_pair=i, rife_total=frames-1, rife_eta_s=round(eta_s,1))
        stage("interpolate", f"RIFE {frames} -> {output_frames}")
        with tel.stage("rife_mp4", gpu=False):
            wan_interpolation.render(video,out,args.fps,args.interpolate,pair_done,
                                    batch=args.speed_profile=="v19.4-restore" or args.speed_profile.startswith("v19.5"),
                                    log=log,crf=args.video_crf)
        used = "x264+rife"
    else:
        stage("encode_mp4", args.video_encoder)
        with tel.stage("mp4_encode", gpu=False):
            used = save_video(video, out, args.fps, args.video_encoder, crf=args.video_crf)
    del video
    peak_alloc = peak_res = None
    if cuda:
        pre = state.get("pre_peak") or (0, 0)
        peak_alloc = max(pre[0], torch.cuda.max_memory_allocated(device)) / 2**30
        peak_res = max(pre[1], torch.cuda.max_memory_reserved(device)) / 2**30
    meta = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if not k.startswith("_")}
    meta.update(width=width, height=height, frames=output_frames, native_frames=frames,
                shared_initial_gb=initial_shared, shared_baseline_gb=mm.shared_baseline,
                temporal_stats=temporal.stats if temporal else None, boundary_ratio=boundary, video_encoder_used=used,
                high=high_path.name, low=low_path.name, seconds=round(time.perf_counter() - state["t0"], 1),
                total_seconds=round(time.perf_counter() - t_start, 1),
                time_to_first_step=round(state["first_step"], 1) if state["first_step"] else None,
                step_seconds=[s.get("host_s") for s in tel.step_times],
                peak_vram_alloc_gb=round(peak_alloc, 2) if peak_alloc is not None else None,
                peak_vram_reserved_gb=round(peak_res, 2) if peak_res is not None else None,
                peak_rss_gb=tel.peaks.get("rss_gb"),
                peak_since_denoise_alloc_gb=round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if cuda else None,
                vram_plan=plan_.as_dict() if plan_ else None,
                attention=attention.resolved if attention else "diffusers-native",
                attention_stats=dict(attention.stats) if attention else None,
                fp8=wan_fp8.snapshot(),
                fp8_dequant=({"on": True, "calls": wan_fp8.STATS.get("bf16_dequant", 0),
                              "bytes": wan_fp8.STATS.get("dequant_bytes", 0)} if FP8_STATS["on"] else None),
                resolved=resolved, fallbacks=fallbacks, optimizations=optimizations,
                profile_applied=getattr(args, "_profile_applied", {}), autotune=autotune_rec,
                streamer=streamer_stats or None, residency=records["residency"] or None,
                expert_release=records["expert_release"] or None, vae_runs=records["vae"] or None,
                stage_seconds={k: v.get("host_s") for k, v in tel.stage_times.items()},
                lifecycle_seconds={r["state"]: round(r["t1"] - r["t0"], 2) for r in tel.stage_log
                                   if r.get("t1") is not None and r["state"] not in ("FINISHED", "FAILED", "CANCELLED")},
                peak_denoise_alloc_gb=records.get("peak_denoise_alloc_gb"),
                peak_denoise_reserved_gb=records.get("peak_denoise_reserved_gb"),
                ram_avail_start_gb=records.get("ram_avail_start_gb"), memory=mm.summary(),
                memory_worst=mm.summary().get("worst_level"),
                cond_cache=records.get("cond_cache"), physical_cap_gb=records.get("physical_cap_gb"),
                embed_cache_hit=(tel.state.get("cache") or {}).get("text") == "hit",
                expert_prefetch=records.get("expert_prefetch"),
                stream_totals=_stream_totals(streamer_stats, tel),
                attention_audit=attention.audit_rows() if attention is not None and attention.audit is not None else None,
                denoise_guard=records.get("denoise_guard"), native_video=records.get("native_video"),
                perf_report=str(out.with_suffix("")) + ".perf.md", **gpu)
    if blocks_cfg is not None:
        meta["chunked_blocks"] = dict(blocks_cfg.stats)
    if resolved.get("fp8_matmul") or args.fp8_matmul:
        log("FP8: " + wan_fp8.summary_line())
    if fallbacks:
        log(f"Fallbacks used: {fallbacks}")
    with tel.stage("saving", gpu=False):
        check = verify_mp4(out)
        meta["mp4_check"] = check
        out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str),
                                            encoding="utf-8")
        if not check["ok"]:
            raise RuntimeError(f"MP4 verification failed for {out.name}: {check['why']}")
    tel.final_result = {"out": str(out), "mp4_bytes": check.get("bytes"),
                        "peak_denoise_alloc_gb": records.get("peak_denoise_alloc_gb"),
                        "memory_worst": meta.get("memory_worst")}
    log(f"Saved {out} ({check.get('bytes', 0) / 2**20:.1f} MiB, verified)")
    return out


def _encode_text(args, support, device, cfg, paths, tel):
    """Positive (and, only with CFG > 1, negative) prompt embeddings on the CPU."""
    import torch

    import wan_text

    negative = args.negative if cfg else None
    if args.t5 == "legacy" or paths.get("text_encoder") is not None:
        return encode_prompts(support, args.prompt, negative, device,
                              text_encoder=paths.get("text_encoder"), tokenizer=paths.get("tokenizer"))
    cache = wan_text.EmbeddingCache(OUT_DIR / "embcache", max_entries=args.embed_cache_size,
                                    enabled=args.embed_cache == "on")
    identity = wan_text.encoder_identity(support)
    outs = []
    for text in [args.prompt] + ([negative] if negative is not None else []):
        key = cache.key(text, 512, identity)
        hit = cache.get(key)
        if hit is not None:
            log(f"Prompt embedding cache hit ({key[:12]}); umT5 not loaded")
            tel.set_lifecycle("ENCODING_PROMPT", "prompt embedding cache hit")
            tel.progress(cache={"text": "hit", "cond": (tel.state.get("cache") or {}).get("cond")})
            tel.write({"type": "embed_cache", "hit": True})
            outs.append(hit)
            continue
        tel.write({"type": "embed_cache", "hit": False})
        tel.progress(cache={"text": "miss", "cond": (tel.state.get("cache") or {}).get("cond")})
        emb = wan_text.encode_streamed(support, text, device, mode="custom" if args.t5 == "stream" else "diffusers",
                                       tokenizer=paths.get("tokenizer"), telemetry=tel, log=log)
        cache.put(key, emb)
        outs.append(emb)
    return outs[0], (outs[1] if len(outs) > 1 else None)


def plan(args) -> None:
    """Model-free checks: files, headers, LoRA fit and the sampling schedule."""
    print(f"Root: {ROOT}")
    high = check_checkpoint(HIGH, args.verify)
    low = check_checkpoint(LOW, args.verify)
    print(f"High: {high}\nLow:  {low}")
    for name in ("model_index.json", "scheduler/scheduler_config.json", "transformer/config.json",
                 "transformer_2/config.json", "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
                 "text_encoder/config.json", "tokenizer/tokenizer.json"):
        if not (SUPPORT / name).is_file():
            raise FileNotFoundError(SUPPORT / name)
    print("Support files: OK")
    if args.lightx2v:
        header = read_header(HIGH)
        for lora in (LORA_HIGH, LORA_LOW):
            size, digest = EXPECTED[lora.name]
            if lora.stat().st_size != size:
                raise ValueError(f"{lora.name}: incomplete download")
            if args.verify and sha256(lora) != digest:
                raise ValueError(f"{lora.name}: SHA-256 mismatch")
            print(f"{lora.name}: {check_lora(lora, header)} layers match the base model")
        sigmas = comfy_beta_sigmas(args.steps, args.shift)
        print(f"LightX2V schedule (shift {args.shift}, beta): sigmas {[round(s, 4) for s in sigmas]}, "
              f"high steps 1-{args.switch_step}, low steps {args.switch_step + 1}-{len(sigmas)}")
    else:
        print(f"Base schedule: UniPC {args.steps} steps, shift {args.shift}, boundary {args.boundary}, cfg {args.cfg}")
    print("Plan OK (nothing was loaded).")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", help="first frame (PNG/JPG)")
    p.add_argument("--prompt", default="")
    p.add_argument("--prompt-file", default="", help="read the prompt from this UTF-8 text file (any length)")
    p.add_argument("--negative", default=DEFAULT_NEGATIVE)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--frames", type=int, default=81)
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-lightx2v", dest="lightx2v", action="store_false",
                   help="base mode: 40 UniPC steps with CFG 3.5 (slow)")
    p.add_argument("--steps", type=int)
    p.add_argument("--switch-step", type=int, default=2, help="LightX2V: last step run by the high expert")
    p.add_argument("--shift", type=float, default=5.0)
    p.add_argument("--boundary", type=float, default=0.9, help="base mode high/low boundary ratio")
    p.add_argument("--cfg", type=float)
    p.add_argument("--cfg2", type=float)
    p.add_argument("--lora-strength", type=float, default=1.0)
    p.add_argument("--blocks-per-group", type=int, default=1)
    p.add_argument("--pin-all", action="store_true",
                   help="page-lock the whole expert in RAM (faster transfers, needs ~15 GB pinnable RAM)")
    p.add_argument("--fp8-matmul", action="store_true", help="FP8 tensor-core matmul (faster, slightly lossy)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out")
    p.add_argument("--plan", action="store_true", help="check files and schedule without loading any model")
    p.add_argument("--verify", action="store_true", help="also SHA-256 the checkpoints (slow)")
    # ---- Round V1-V10 engine options (see VIDEO-ENGINE-AUDIT.md); every one can be turned off
    g = p.add_argument_group("Nova video engine (Round V1-V10)")
    g.add_argument("--engine", choices=("optimized", "baseline"), default="optimized",
                   help="optimized: exact chunked blocks + VRAM governor + early VAE release; "
                        "baseline: the stock diffusers block path of before Round V1")
    g.add_argument("--profile", choices=("off", "light", "detailed"), default="light",
                   help="telemetry level; detailed adds per-block CUDA events (one sync per step)")
    g.add_argument("--heartbeat-s", type=float, default=5.0)
    g.add_argument("--stall-s", type=float, default=900.0, help="flag the heartbeat as stalled after this")
    g.add_argument("--shared-limit-gb", type=float, default=1.5,
                   help="Windows shared GPU memory above this is reported as oversubscription")
    g.add_argument("--on-shared-memory", choices=("warn", "abort"), default="warn")
    g.add_argument("--vram-cap", type=float, default=7.0, help="GiB the engine may use at most")
    g.add_argument("--vram-margin", type=float, default=0.5, help="GiB left free below what is free at start")
    g.add_argument("--no-hard-cap", dest="hard_cap", action="store_false",
                   help="do not set the per-process allocator cap (allows driver sysmem fallback)")
    g.add_argument("--force", action="store_true", help="baseline: run even if the VRAM estimate does not fit")
    g.add_argument("--chunk", default="auto",
                   help="tokens per chunk in the optimized block: auto | auto-safe (V19.5: keeps 0.6 GiB free) | auto-max (also tries 24k-48k) | N | off")
    g.add_argument("--attention", default="auto",
                   choices=("auto", "sdpa", "flash", "efficient", "cudnn", "sage", "hybrid", "reference"))
    g.add_argument("--allow-approximate", action="store_true", help="permit approximate kernels (sage)")
    g.add_argument("--rope-precision", choices=("fp64", "fp32"), default="fp64")
    g.add_argument("--weight-stream", choices=("diffusers", "custom"), default="diffusers",
                   help="custom = double-buffered event-driven streamer (EXPERIMENTAL until benchmarked)")
    g.add_argument("--stream-slots", type=int, default=2, help="custom streamer slots (3 = triple buffering)")
    g.add_argument("--resident-blocks", default="0",
                   help="custom streamer: blocks kept on the GPU for the whole run: N | auto (V12 planner)")
    g.add_argument("--t5", choices=("stream", "diffusers", "legacy"), default="stream",
                   help="stream: CPU embedding + 2-slot block streaming; legacy: pre-V1 path (10.7 GiB peak)")
    g.add_argument("--embed-cache", choices=("on", "off"), default="on")
    g.add_argument("--embed-cache-size", type=int, default=64)
    g.add_argument("--vae-release", choices=("early", "step1"), default="early")
    g.add_argument("--step-cache", default=None, help="EXPERIMENTAL: fbcache:<threshold> (off by default)")
    g.add_argument("--video-encoder", choices=("x264", "nvenc"), default="x264")
    g.add_argument("--save-latents", default="", help="also save the final latents (.pt) for quality checks")
    # ---- Round V11-V15 (see VIDEO-ENGINE-V11-V15.md); defaults keep the pre-V11 behaviour
    v = p.add_argument_group("Nova video engine (Round V11-V15)")
    v.add_argument("--speed-profile", default="quality",
                   help="v19.2-{native,highres,sparse,interpolation,turbo,auto} (FP8 except auto) | quality (default, exact, unchanged) | balanced (custom stream + cuDNN + BF16) | "
                        "turbo-fp8 (+ FP8 matmul, APPROXIMATE) | auto (V15 controller, EXPERIMENTAL)")
    v.add_argument("--quality-pref", choices=("exact", "balanced", "fast"), default="exact",
                   help="auto profile: what the controller may enable (fast = approximate knobs allowed)")
    v.add_argument("--no-attention-fallback", dest="attention_fallback", action="store_false",
                   help="fail instead of falling back to memory-efficient SDPA when the chosen kernel is unavailable")
    v.add_argument("--residency", choices=("off", "static", "adaptive"), default="static",
                   help="custom streamer: off = never keep blocks resident; static = --resident-blocks; "
                        "adaptive = also re-plan between steps from the measured peak (V12)")
    v.add_argument("--triple-buffer", action="store_true", help="custom streamer: 3 slots (prefetch distance 2)")
    v.add_argument("--expert-release", choices=("legacy", "gc", "eager"), default="gc",
                   help="how the high-noise expert leaves RAM at the swap: gc (default: full gc pass when the low "
                        "expert starts), eager (drop its tensors at the swap), legacy (pre-V11)")
    v.add_argument("--fp8-audit", action="store_true",
                   help="with --fp8-matmul: profile one FP8 Linear once and record the CUDA kernel names")
    v.add_argument("--vae-tiling", default="default",
                   help="default (diffusers 256/192, unchanged) | auto (fewest tiles that fit, 64 px overlap, "
                        "OOM step-down) | off | <H>x<W>[:<overlap>]")
    v.add_argument("--vae-dtype", choices=("fp32", "bf16", "fp16"), default="fp32",
                   help="fp32 = reference; bf16/fp16 are APPROXIMATE (NaN/Inf -> automatic FP32 recompute)")
    v.add_argument("--vae-channels-last", action="store_true", help="EXPERIMENTAL channels_last_3d VAE weights")
    w = p.add_argument_group("Nova video engine (Round V16-V18)")
    w.add_argument("--live", choices=("auto", "off"), default="auto",
                   help="V16 live dashboard in this console for direct runs (auto: only in an interactive console)")
    w.add_argument("--memory-guard", choices=("warn", "abort"), default="warn",
                   help="V17: on critical RAM/VRAM pressure before a stage, warn (default) or stop with advice")
    w.add_argument("--memory-aware-vae", choices=("on", "off"), default="on",
                   help="V17/V18: bound VAE tile plans by the PHYSICALLY free VRAM (other processes excluded)")
    w.add_argument("--residency-model", choices=("v2", "v1"), default="v2",
                   help="V17.1 adaptive residency from the measured denoise peak allocated (v2) or V12 (v1)")
    w.add_argument("--frame-convert", choices=("gpu", "legacy"), default="gpu",
                   help="V18: float->uint8 frame conversion on the GPU (bit-identical) or the stock CPU path")
    x = p.add_argument_group("Nova video engine (Round V19.1)")
    x.add_argument("--physical-cap", choices=("on", "off"), default="off",
                   help="V19.1: lower the hard VRAM cap to the PHYSICALLY free VRAM (other processes excluded) so the "
                        "allocator reuses its cache instead of spilling into shared GPU memory")
    x.add_argument("--fp8-amax", choices=("fast", "stock"), default="stock",
                   help="V19.1 with --fp8-matmul: single-pass aminmax activation scale (bit-identical, no "
                        "activation-sized abs() copy) or the stock comfy_kitchen expression")
    x.add_argument("--cond-cache", choices=("on", "off"), default="off",
                   help="V19.1: persistent cache of the VAE conditioning latents (bit-identical hits only)")
    x.add_argument("--cond-cache-size", type=int, default=32, help="conditioning cache: max entries (LRU)")
    x.add_argument("--expert-prefetch", choices=("off", "on"), default="off",
                   help="V19.1 EXPERIMENTAL: warm the file cache with the low expert during the high steps, only "
                        "when free RAM >= file size + 6 GB; stops under RAM pressure")
    v.add_argument("--history", choices=("on", "off"), default="on",
                   help="append measured results to outputs\\wan\\perf-history.jsonl (used by --speed-profile auto)")
    x.add_argument("--temporal", choices=("dense","sparse","window"), default="dense")
    x.add_argument("--density", type=float, default=0.5)
    x.add_argument("--low-density", type=float, help="Override density for the low-noise expert")
    x.add_argument("--dense-every", type=int, default=5)
    x.add_argument("--interpolate", type=int, choices=(1,2,4), default=1)
    y = p.add_argument_group("Nova video engine (Round V19.5, quality recovery)")
    y.add_argument("--image-fit", choices=("legacy", "crop", "aspect", "pad"), default="legacy",
                   help="aspect: keep the whole picture, video size follows its proportions inside the same pixel "
                        "budget (as official Wan I2V); pad: borders; crop: centre crop; legacy: crop without EXIF")
    y.add_argument("--low-sampler", choices=("euler", "sde"), default="euler",
                   help="low-noise steps: euler | sde (dpmpp_2m_sde, as in the checkpoint author's ComfyUI workflow)")
    y.add_argument("--cond-encode", choices=("vram", "fixed"), default="vram",
                   help="tiles for encoding the input picture: vram = depends on free VRAM (before the V19.5 second "
                        "pass); fixed = only on the video size, so the same seed gives the same video")
    y.add_argument("--latent-precision", choices=("bf16", "fp32"), default="bf16",
                   help="precision of the video latents between steps: fp32 = as the official Wan code; bf16 = "
                        "behaviour of all profiles before the V19.5 second pass")
    y.add_argument("--sigma-schedule", choices=("beta", "distill"), default="beta",
                   help="LightX2V steps: beta = checkpoint author's workflow; distill = LightX2V training timesteps")
    y.add_argument("--dense-layers", default="", help="INT8 attention modes: 0-based blocks kept exact, e.g. 0,1,38-39")
    y.add_argument("--dense-steps", default="", help="INT8 attention modes: 1-based steps kept exact, e.g. 1")
    y.add_argument("--cross-attention", choices=("auto", "dense", "same"), default="auto",
                   help="auto: exact in hybrid mode, same kernel as self-attention otherwise")
    y.add_argument("--attention-audit", action="store_true",
                   help="diagnostics (slower): generate with the exact kernel and record the INT8 error per layer/step")
    y.add_argument("--denoise-guard", choices=("on", "off"), default="off",
                   help="limit allocator growth per step, repeat a step with a smaller chunk on OOM, hand back "
                        "expert file pages when RAM runs out (exact maths)")
    y.add_argument("--video-crf", type=int, default=None, help="x264 CRF of the MP4 (default: stock quality 5 = CRF 25)")
    y.add_argument("--save-native", choices=("on", "off"), default="off",
                   help="with --interpolate: also save the generated frames before RIFE")
    argv_list = list(sys.argv[1:] if argv is None else argv)
    args = p.parse_args(argv_list)
    import wan_profiles

    args._explicit = wan_profiles.explicit_dests(p, argv_list)
    wan_profiles.apply(args, args._explicit, log=None)
    if args.speed_profile.startswith(("v19.2","v19.3","v19.4","v19.5")) or args.interpolate != 1:
        from wan_highres import native_frames
        try:
            native_frames(args.frames, args.interpolate)
        except ValueError as exc:
            p.error(str(exc))
        if min(args.width,args.height,args.fps) <= 0 or args.width%16 or args.height%16:
            p.error("Use positive multiples of 16 and positive FPS")
    if args.temporal != "dense" and (not args.allow_approximate or args.engine != "optimized"):
        p.error("Temporal sparsity needs --engine optimized --allow-approximate")
    if args.low_density is not None and not 0 < args.low_density <= 1:
        p.error("Invalid low expert density")
    if args.video_crf is not None and not 0 <= args.video_crf <= 40:
        p.error("--video-crf must be 0..40")
    import wan_attention

    try:
        wan_attention.parse_index_list(args.dense_layers), wan_attention.parse_index_list(args.dense_steps)
    except ValueError as exc:
        p.error(str(exc))
    if not 0 < args.density <= 1 or args.dense_every < 0:
        p.error("Invalid density or dense interval")
    if str(args.resident_blocks) != "auto":
        try:
            args.resident_blocks = int(args.resident_blocks)
        except ValueError:
            p.error("--resident-blocks must be a number or auto")
    if args.prompt_file:
        args.prompt = Path(args.prompt_file).read_text(encoding="utf-8-sig").strip()
    if args.steps is None:
        args.steps = 4 if args.lightx2v else 40
    if args.cfg is None:
        args.cfg = 1.0 if args.lightx2v else 3.5
    return args


def main(argv=None) -> None:
    args = parse(argv)
    if args.speed_profile != "quality":
        import wan_profiles

        log(f"Speed profile {args.speed_profile}: {wan_profiles.DESCRIPTIONS[args.speed_profile]}"
            f"{'; set ' + str(args._profile_applied) if args._profile_applied else ''}")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if args.plan:
        plan(args)
        return
    if not args.image:
        raise SystemExit("--image is required (or use wan_chain.py to make the first frame with Qwen Image)")
    try:
        out = generate(args)
    except (KeyboardInterrupt, Cancelled):
        log("Cancelled: the job stopped cleanly (heartbeat marked CANCELLED, logs kept)")
        raise SystemExit(130)
    if os.name == "nt" and not os.environ.get("WAN_NO_OPEN"):
        os.startfile(out)


if __name__ == "__main__":
    main()
