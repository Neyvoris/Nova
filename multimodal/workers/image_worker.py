# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch", "torchvision", "transformers>=5.17", "accelerate", "peft",
#   "pillow", "safetensors", "diffusers @ git+https://github.com/huggingface/diffusers.git",
# ]
# [tool.uv.sources]
# torch = { index = "pytorch" }
# torchvision = { index = "pytorch" }
# [[tool.uv.index]]
# name = "pytorch"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
"""Qwen Image 2.1 Uncensored Omni worker: generation, editing, reference images.

Memory modes (job["offload"]):
  staged      (default) Sequential component loading. The Qwen3-VL text encoder
              (17 GB BF16) streams block by block to the GPU and encodes the prompt
              and condition images, then is freed. Only then is the 14 GB
              transformer loaded and streamed block by block on a side CUDA
              stream, with the VAE on the GPU (tiled when supported). At most one
              big component is in RAM at a time.
  sequential  The proven tools\\test_omni.py path: whole pipeline with
              enable_sequential_cpu_offload (slower, kept as the fallback; the
              controller retries a failed staged job in this mode).
The loaded pipeline is kept between jobs in sequential mode only.
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import Cancelled, emit, serve  # noqa: E402

def _nova_models_dir():
    """Models folder: NOVA_MODELS_DIR, else "models_dir" in nova.config.json
    (written by Install-Nova.cmd), else <repo>\\models."""
    import json as _json, os as _os
    from pathlib import Path as _Path
    env = _os.environ.get("NOVA_MODELS_DIR")
    if env:
        return _Path(env)
    repo = _Path(__file__).resolve().parents[2]
    try:
        cfg = _json.loads((repo / "nova.config.json").read_text(encoding="utf-8-sig"))
        if cfg.get("models_dir"):
            return _Path(cfg["models_dir"])
    except (OSError, ValueError):
        pass
    return repo / "models"


ROOT = Path(os.environ.get("QWEN_IMAGE_ROOT", str(_nova_models_dir() / "Qwen-Image-2.1-Uncensored-Omni-BF16")))
TURBO = ROOT / "_chatrlabs" / "chatrlabs-omni-turbo-4step-fp32.safetensors"
_cache = {"pipe": None, "turbo": None}


def free():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_images(paths):
    from PIL import Image, ImageOps

    out = []
    for p in paths or []:
        with Image.open(p) as im:
            out.append(ImageOps.exif_transpose(im).convert("RGBA"))
    return out


def turbo_scheduler(pipe):
    from diffusers import FlowMatchEulerDiscreteScheduler

    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, shift_terminal=None)


def step_callback(api, steps):
    _, check, _, progress = api

    def cb(pipe, i, t, kwargs):
        progress(i + 1, steps, "denoise")
        return {}

    return cb


def sizes_for(job, images, resolution):
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions

    if job.get("width") and job.get("height"):
        return int(job["width"]), int(job["height"])
    if images:
        w, h, _ = calculate_dimensions(resolution * resolution, images[0].size[0] / images[0].size[1])
        return w, h
    return resolution, resolution


def run_sequential(job, api, images, width, height, steps, cfg):
    import torch
    from diffusers import QwenImage21Pipeline

    _, check, stage, _ = api
    turbo = bool(job.get("turbo", True))
    if _cache["pipe"] is None or _cache["turbo"] != turbo:
        _cache["pipe"] = None
        free()
        stage("load_pipeline", "sequential CPU offload")
        pipe = QwenImage21Pipeline.from_pretrained(str(ROOT), torch_dtype=torch.bfloat16, local_files_only=True,
                                                   low_cpu_mem_usage=True)
        if turbo:
            pipe.load_lora_weights(str(TURBO.parent), weight_name=TURBO.name, adapter_name="turbo",
                                   local_files_only=True)
            turbo_scheduler(pipe)
        pipe.enable_sequential_cpu_offload()
        _cache.update(pipe=pipe, turbo=turbo)
    pipe = _cache["pipe"]
    stage("denoise", f"{steps} steps")
    with torch.inference_mode():
        return pipe(prompt=job["prompt"], negative_prompt=job.get("negative") if cfg > 1 else None,
                    image=images or None, width=width, height=height, num_inference_steps=steps,
                    true_cfg_scale=cfg, use_kv_cache=True, output_resolution=job.get("resolution", 1024),
                    generator=torch.Generator("cuda").manual_seed(int(job.get("seed", 42))),
                    callback_on_step_end=step_callback(api, steps)).images[0]


def run_staged(job, api, images, width, height, steps, cfg):
    import torch
    from diffusers import QwenImage21Pipeline
    from diffusers.hooks import apply_group_offloading
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions

    _, check, stage, _ = api
    _cache["pipe"] = None
    free()
    cuda = torch.device("cuda")
    resolution = int(job.get("resolution", 1024))
    prompts = [job["prompt"]] + ([job.get("negative") or " "] if cfg > 1 else [])

    # 1. text encoder only
    stage("text_encoder", "Qwen3-VL, streamed")
    te_pipe = QwenImage21Pipeline.from_pretrained(str(ROOT), transformer=None, vae=None, torch_dtype=torch.bfloat16,
                                                  local_files_only=True, low_cpu_mem_usage=True)
    apply_group_offloading(te_pipe.text_encoder, onload_device=cuda, offload_type="block_level",
                           num_blocks_per_group=2, use_stream=True, low_cpu_mem_usage=True)
    input_images = []
    for img in images:
        iw, ih, _ = calculate_dimensions(resolution * resolution, img.size[0] / img.size[1])
        input_images.append(te_pipe.image_processor.resize(img, width=iw, height=ih))
    cache = {}
    with torch.inference_mode():
        for p in prompts:
            e, m, ipm = te_pipe.encode_prompt(prompt=p, image=input_images or None, device=cuda)
            cache[p] = tuple(None if x is None else x.cpu() for x in (e, m, ipm))
            check()
    del te_pipe
    free()

    # 2. transformer + VAE
    stage("load_transformer", "14 GB BF16, block streaming")
    pipe = QwenImage21Pipeline.from_pretrained(str(ROOT), text_encoder=None, torch_dtype=torch.bfloat16,
                                               local_files_only=True, low_cpu_mem_usage=True)
    if job.get("turbo", True):
        pipe.load_lora_weights(str(TURBO.parent), weight_name=TURBO.name, adapter_name="turbo",
                               local_files_only=True)
        turbo_scheduler(pipe)
    apply_group_offloading(pipe.transformer, onload_device=cuda, offload_type="block_level",
                           num_blocks_per_group=1, use_stream=True, non_blocking=True, low_cpu_mem_usage=True)
    pipe.vae.to(cuda)
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    def encode_cached(prompt=None, image=None, device=None, num_images_per_prompt=1, **_):
        key = prompt if isinstance(prompt, str) else prompt[0]
        return tuple(None if x is None else x.to(device or cuda) for x in cache[key])

    pipe.encode_prompt = encode_cached
    stage("denoise", f"{steps} steps")
    with torch.inference_mode():
        image = pipe(prompt=prompts[0], negative_prompt=prompts[1] if cfg > 1 else None, image=images or None,
                     width=width, height=height, num_inference_steps=steps, true_cfg_scale=cfg,
                     use_kv_cache=True, output_resolution=resolution,
                     generator=torch.Generator("cuda").manual_seed(int(job.get("seed", 42))),
                     callback_on_step_end=step_callback(api, steps)).images[0]
    del pipe
    free()
    return image


def run_job(job, api):
    import torch

    os.environ["HF_HUB_OFFLINE"] = "1"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check PyTorch and the NVIDIA driver.")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    images = load_images(job.get("images"))
    turbo = bool(job.get("turbo", True))
    steps = int(job.get("steps") or (4 if turbo else 40))
    cfg = float(job.get("cfg") or (1.0 if turbo else 4.0))
    width, height = sizes_for(job, images, int(job.get("resolution", 1024)))
    runner = run_sequential if job.get("offload") == "sequential" else run_staged
    image = runner(job, api, images, width, height, steps, cfg)
    out = Path(job["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out)
    meta = {"width": image.size[0], "height": image.size[1], "steps": steps, "cfg": cfg, "turbo": turbo,
            "seed": job.get("seed"), "offload": job.get("offload", "staged"), "seconds": round(time.time() - t0, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
            "model": "Qwen-Image-2.1-Uncensored-Omni-BF16"}
    out.with_suffix(".json").write_text(json.dumps({**meta, "prompt": job["prompt"], "inputs": job.get("images")},
                                                   ensure_ascii=False, indent=1), encoding="utf-8")
    emit("preview", job=job["id"], path=str(out))
    return [str(out)], meta


if __name__ == "__main__":
    serve(run_job)
