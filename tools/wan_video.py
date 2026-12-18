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
"""
from __future__ import annotations

import argparse
import gc
import hashlib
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
    print(f"[{stamp}] {msg}{extra}", flush=True)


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


def make_turbo_scheduler(sigmas: list[float]):
    from diffusers import FlowMatchEulerDiscreteScheduler

    class FixedSigmaEuler(FlowMatchEulerDiscreteScheduler):
        """Euler flow-matching with a fixed sigma list (shift already applied)."""

        def set_timesteps(self, num_inference_steps=None, device=None, **kwargs):
            return super().set_timesteps(sigmas=list(self.fixed_sigmas), device=device)

    sched = FixedSigmaEuler(num_train_timesteps=1000, shift=1.0)
    sched.fixed_sigmas = sigmas
    return sched


def make_base_scheduler(support: Path, shift: float):
    from diffusers import UniPCMultistepScheduler

    return UniPCMultistepScheduler.from_pretrained(str(support), subfolder="scheduler", flow_shift=shift)


# ------------------------------------------------------------------ models
FP8_STATS = {"on": False, "calls": 0, "bytes": 0}   # counted only with --profile detailed


def set_fp8_matmul(enabled: bool) -> None:
    """Default: dequantize each FP8 weight to BF16 just before its matmul (exact
    checkpoint values, BF16 compute). With enabled=True the activations are also
    cast to FP8 and the matmul runs on FP8 tensor cores (faster, slightly lossy)."""
    import torch.nn.functional as F
    from diffusers.quantizers.comfy.utils import ComfyLinear

    if not hasattr(ComfyLinear, "_wan_original_forward"):
        ComfyLinear._wan_original_forward = ComfyLinear.forward

    def bf16_forward(self, inputs):
        weight = self.weight
        w = weight.dequantize().to(weight.dtype)
        if FP8_STATS["on"]:
            FP8_STATS["calls"] += 1
            FP8_STATS["bytes"] += w.numel() * w.element_size()
        return F.linear(inputs.to(weight.dtype), w, self.bias)

    def fp8_forward(self, inputs):
        # diffusers' group offloading rebuilds the weight wrapper through __tensor_unflatten__, which drops the
        # Comfy-specific attributes ComfyLinear reads (pre_quant_scale, input_scale, comfy_quant). The checkpoint
        # has none of them (plain per-tensor FP8), so restoring the defaults is exact.
        weight = self.weight
        if not hasattr(weight, "pre_quant_scale"):
            weight.pre_quant_scale = None
            weight.input_scale = None
            weight.comfy_quant = {}
        return ComfyLinear._wan_original_forward(self, inputs)

    ComfyLinear.forward = fp8_forward if enabled else bf16_forward


def load_expert(path: Path, support: Path, subfolder: str, lora: Path | None, lora_strength: float,
                onload, blocks_per_group: int, pin_all: bool, blocks_cfg=None, weight_stream: str = "diffusers",
                stream_slots: int = 2, resident_blocks: int = 0, telemetry=None, step_cache: str | None = None,
                cancelled=None):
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
    if weight_stream == "custom" and onload.type == "cuda":
        from wan_stream import BlockStreamer, move_module_tensors

        move_module_tensors(model, onload, recurse_skip=("blocks",))
        model._nova_streamer = BlockStreamer(model.blocks, onload, slots=stream_slots, resident=resident_blocks,
                                             telemetry=telemetry, log=log, pin_staging=True)
        mode = f"custom streamer, {stream_slots} slots, {resident_blocks} resident"
    else:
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


def save_video(frames, out: Path, fps: int, encoder: str = "x264", log=log) -> str:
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
    export_to_video(list(np.asarray(frames)), str(out), fps=fps)
    return "x264"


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
    tel = wan_telemetry.Telemetry(out.with_suffix(""), level=args.profile, heartbeat_s=args.heartbeat_s,
                                  shared_limit_gb=args.shared_limit_gb, on_shared=args.on_shared_memory,
                                  job=hooks.get("job", out.stem), stall_s=args.stall_s, log=log)
    tel.start_heartbeat()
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
        tel.finish(True, meta=_meta(args))
        return result
    except BaseException as error:
        tel.finish(False, error=f"{type(error).__name__}: {error}", meta=_meta(args))
        raise


def _meta(args) -> dict:
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "prompt"}


def _generate(args, paths, hooks, tel, stage, cancelled, optimized, out):
    import numpy as np
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
    from PIL import Image

    import wan_vram

    support = Path(paths.get("support", SUPPORT))
    high_path, low_path = Path(paths.get("high", HIGH)), Path(paths.get("low", LOW))
    lora_high = Path(paths.get("lora_high", LORA_HIGH)) if args.lightx2v else None
    lora_low = Path(paths.get("lora_low", LORA_LOW)) if args.lightx2v else None
    t_start = time.perf_counter()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check PyTorch and the NVIDIA driver.")
    torch.manual_seed(args.seed)
    set_fp8_matmul(args.fp8_matmul)
    width, height = snap(args.width), snap(args.height)
    frames = ((args.frames - 1) // 4) * 4 + 1  # Wan needs 4k+1 frames
    with tel.stage("image_preprocess", gpu=False):
        image = fit_image(Image.open(args.image), width, height)
    log(f"{width}x{height}, {frames} frames, seed {args.seed}, engine {args.engine}, "
        f"{'LightX2V ' + str(args.steps) + ' steps' if args.lightx2v else 'base ' + str(args.steps) + ' steps'}")

    # 0. VRAM budget, hard cap and preflight (no model loaded yet)
    budget = None
    plan_ = None
    if device.type == "cuda":
        gov = wan_vram.VramGovernor(cap_gb=args.vram_cap, margin_gb=args.vram_margin, hard_cap=args.hard_cap,
                                    log=log)
        budget = gov.setup(device)
        chunk = None if not optimized else ("auto" if args.chunk == "auto" else
                                            (None if args.chunk in ("off", "0") else int(args.chunk)))
        plan_ = wan_vram.plan(width, height, frames, budget, chunk=chunk if optimized else None,
                              inplace=not args.step_cache, stream_slots=args.stream_slots,
                              resident_blocks=args.resident_blocks)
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

    blocks_cfg = None
    attention = None
    if optimized:
        import wan_attention
        import wan_blocks

        attention = wan_attention.Attention(args.attention, args.allow_approximate, log=log)
        if device.type == "cuda":
            attention.setup(device)
        blocks_cfg = wan_blocks.BlockConfig(chunk=plan_.chunk if plan_ else None, inplace=not args.step_cache,
                                            rope_precision=args.rope_precision, attention=attention,
                                            telemetry=tel, cancelled=cancelled)

    # 1. text
    stage("text_encoder", "umT5-XXL")
    cfg = args.cfg > 1.0
    with tel.stage("text_encoder"):
        pos, neg = _encode_text(args, support, device, cfg, paths, tel)

    # 2. schedule and boundary
    if args.lightx2v:
        sigmas = comfy_beta_sigmas(args.steps, args.shift)
        scheduler = make_turbo_scheduler(sigmas)
        steps = len(sigmas)
        switch = min(max(args.switch_step, 1), steps)
        ts = [s * 1000 for s in sigmas]
        boundary = (ts[switch - 1] + ts[switch]) / 2000 if switch < steps else 0.0
        log(f"Sigmas {[round(s, 4) for s in sigmas]}: high expert steps 1-{switch}, low expert steps {switch + 1}-{steps}")
    else:
        scheduler = make_base_scheduler(support, args.shift)
        steps, boundary = args.steps, args.boundary

    stage("load_high", high_path.name)
    # 3. VAE (encodes the conditioning video on the GPU, then is parked in RAM)
    with tel.stage("vae_load", gpu=False):
        vae = paths.get("vae") or AutoencoderKLWan.from_pretrained(str(support), subfolder="vae",
                                                                    torch_dtype=torch.float32)
        vae.enable_tiling()
        vae.to(device)
    vstate = {"parked": False}
    if optimized and args.vae_release == "early":
        original_encode = vae.encode

        def encode_then_park(*a, **k):
            with tel.stage("vae_encode"):
                result = original_encode(*a, **k)
                if result is not None and hasattr(result, "latent_dist"):
                    dist = result.latent_dist
                    dist.mode()                  # materialise on the GPU before the VAE leaves
            if not vstate["parked"] and device.type == "cuda":
                vae.to("cpu")
                torch.cuda.empty_cache()
                vstate["parked"] = True
                log("VAE parked in RAM right after encoding the conditioning frames")
            return result

        vae.encode = encode_then_park
    else:
        original_encode = vae.encode

        def encode_timed(*a, **k):
            with tel.stage("vae_encode"):
                return original_encode(*a, **k)

        vae.encode = encode_timed

    common = dict(onload=device, blocks_per_group=args.blocks_per_group, pin_all=args.pin_all,
                  blocks_cfg=blocks_cfg, weight_stream=args.weight_stream if optimized else "diffusers",
                  stream_slots=args.stream_slots, resident_blocks=args.resident_blocks, telemetry=tel,
                  step_cache=args.step_cache, cancelled=cancelled)
    with tel.stage("load_high", gpu=False):
        high = load_expert(high_path, support, "transformer", lora_high, args.lora_strength, **common)
    pipe = WanImageToVideoPipeline(tokenizer=None, text_encoder=None, vae=vae, scheduler=scheduler,
                                   transformer=high, transformer_2=None, image_encoder=None,
                                   image_processor=None, boundary_ratio=boundary)
    original_pre = pipe.video_processor.preprocess

    def preprocess_timed(*a, **k):
        with tel.stage("image_to_tensor", gpu=False):
            return original_pre(*a, **k)

    pipe.video_processor.preprocess = preprocess_timed
    del high
    state = {"switched": False, "t0": time.perf_counter(), "first_step": None, "open": False}
    stage("denoise", "high-noise expert")

    def step_pre(module, args_, kwargs=None):
        if not state["open"]:
            i = len(state.setdefault("done", []))
            tel.step_begin(i + 1, steps, "low" if state["switched"] else "high")
            state["open"] = True

    hook_handles = []

    def watch(model):
        hook_handles.append(model.register_forward_pre_hook(step_pre))

    watch(pipe.transformer)

    def on_step_end(p, i, t, kwargs):
        rec = tel.step_end()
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
        if (not state["switched"] and nxt < len(p.scheduler.timesteps)
                and float(p.scheduler.timesteps[nxt]) < boundary * 1000):
            log("Boundary reached: freeing high-noise expert")
            stage("load_low", low_path.name)
            with tel.stage("swap_experts", gpu=False):
                old = p.transformer
                p.transformer = None
                free(old)
                del old
                free()
                p.transformer_2 = load_expert(low_path, support, "transformer_2", lora_low, args.lora_strength,
                                              **common)
            watch(p.transformer_2)
            state["switched"] = True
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
    if not state["switched"] and boundary > 0:
        log("Warning: the low-noise expert was never used (boundary not reached)")
    log("Denoising done, freeing experts")
    with tel.stage("free_experts", gpu=False):
        old_high, old_low = pipe.transformer, pipe.transformer_2
        pipe.transformer = None
        pipe.transformer_2 = None
        free(old_high, old_low)
        del old_high, old_low
        free()
    if args.save_latents:
        torch.save(latents.detach().float().cpu(), args.save_latents)
        log(f"Latents saved to {args.save_latents}")

    # 4. decode
    stage("decode", "Wan 2.1 VAE, tiled")
    vae.encode = original_encode
    with tel.stage("vae_decode"):
        vae.to(device)
        with torch.inference_mode():
            latents = latents.to(device=device, dtype=vae.dtype)
            mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(latents)
            std = torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(latents)
            video = vae.decode(latents * std + mean, return_dict=False)[0]
            video = pipe.video_processor.postprocess_video(video, output_type="np")[0]
        vae.to("cpu")
        free()
    stage("encode_mp4", args.video_encoder)
    with tel.stage("mp4_encode", gpu=False):
        used = save_video(video, out, args.fps, args.video_encoder)
    meta = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    meta.update(width=width, height=height, frames=frames, boundary_ratio=boundary, video_encoder_used=used,
                high=high_path.name, low=low_path.name, seconds=round(time.perf_counter() - state["t0"], 1),
                total_seconds=round(time.perf_counter() - t_start, 1),
                time_to_first_step=round(state["first_step"], 1) if state["first_step"] else None,
                step_seconds=[s.get("host_s") for s in tel.step_times],
                peak_vram_alloc_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else None,
                vram_plan=plan_.as_dict() if plan_ else None,
                attention=attention.resolved if attention else "diffusers-native",
                fp8_dequant=dict(FP8_STATS) if FP8_STATS["on"] else None,
                perf_report=str(out.with_suffix("")) + ".perf.md")
    if blocks_cfg is not None:
        meta["chunked_blocks"] = dict(blocks_cfg.stats)
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Saved {out}")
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
            tel.write({"type": "embed_cache", "hit": True})
            outs.append(hit)
            continue
        tel.write({"type": "embed_cache", "hit": False})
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
    # ---- Round V1-V10 engine options (see docs/notes/VIDEO-ENGINE-AUDIT.md); every one can be turned off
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
    g.add_argument("--chunk", default="auto", help="tokens per chunk in the optimized block: auto | N | off")
    g.add_argument("--attention", default="auto",
                   choices=("auto", "sdpa", "flash", "efficient", "cudnn", "sage", "reference"))
    g.add_argument("--allow-approximate", action="store_true", help="permit approximate kernels (sage)")
    g.add_argument("--rope-precision", choices=("fp64", "fp32"), default="fp64")
    g.add_argument("--weight-stream", choices=("diffusers", "custom"), default="diffusers",
                   help="custom = double-buffered event-driven streamer (EXPERIMENTAL until benchmarked)")
    g.add_argument("--stream-slots", type=int, default=2)
    g.add_argument("--resident-blocks", type=int, default=0)
    g.add_argument("--t5", choices=("stream", "diffusers", "legacy"), default="stream",
                   help="stream: CPU embedding + 2-slot block streaming; legacy: pre-V1 path (10.7 GiB peak)")
    g.add_argument("--embed-cache", choices=("on", "off"), default="on")
    g.add_argument("--embed-cache-size", type=int, default=64)
    g.add_argument("--vae-release", choices=("early", "step1"), default="early")
    g.add_argument("--step-cache", default=None, help="EXPERIMENTAL: fbcache:<threshold> (off by default)")
    g.add_argument("--video-encoder", choices=("x264", "nvenc"), default="x264")
    g.add_argument("--save-latents", default="", help="also save the final latents (.pt) for quality checks")
    args = p.parse_args(argv)
    if args.prompt_file:
        args.prompt = Path(args.prompt_file).read_text(encoding="utf-8-sig").strip()
    if args.steps is None:
        args.steps = 4 if args.lightx2v else 40
    if args.cfg is None:
        args.cfg = 1.0 if args.lightx2v else 3.5
    return args


def main(argv=None) -> None:
    args = parse(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if args.plan:
        plan(args)
        return
    if not args.image:
        raise SystemExit("--image is required (or use wan_chain.py to make the first frame with Qwen Image)")
    out = generate(args)
    if os.name == "nt" and not os.environ.get("WAN_NO_OPEN"):
        os.startfile(out)


if __name__ == "__main__":
    main()
