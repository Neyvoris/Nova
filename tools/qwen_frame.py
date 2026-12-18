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
"""First frame for the Wan I2V chain, made with Qwen Image 2.1 Uncensored Omni.

Same model, Turbo LoRA and low-VRAM settings as test_omni.py, but
non-interactive so wan_chain.py can call it. Runs in its own process so all of
its RAM and VRAM is returned before Wan starts.
"""
import argparse
import os
from pathlib import Path
from time import perf_counter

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


ROOT = Path(os.environ.get("QWEN_IMAGE_ROOT") or _nova_models_dir() / "Qwen-Image-2.1-Uncensored-Omni-BF16")
ADAPTER = ROOT / "_chatrlabs" / "chatrlabs-omni-turbo-4step-fp32.safetensors"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", default="")
    p.add_argument("--prompt-file", help="read the prompt from this UTF-8 text file (any length)")
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.prompt_file:
        a.prompt = Path(a.prompt_file).read_text(encoding="utf-8-sig").strip()
    if not a.prompt:
        p.error("--prompt or --prompt-file is required")

    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Pipeline

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check PyTorch and NVIDIA driver.")
    start = perf_counter()
    pipe = QwenImage21Pipeline.from_pretrained(str(ROOT), torch_dtype=torch.bfloat16,
                                               local_files_only=True, low_cpu_mem_usage=True)
    pipe.load_lora_weights(str(ADAPTER.parent), weight_name=ADAPTER.name, adapter_name="turbo",
                           local_files_only=True)
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, shift_terminal=None)
    pipe.enable_sequential_cpu_offload()
    print(f"Qwen Image setup: {perf_counter() - start:.1f} s", flush=True)
    with torch.inference_mode():
        image = pipe(prompt=a.prompt, width=a.width, height=a.height, num_inference_steps=a.steps,
                     true_cfg_scale=1.0, use_kv_cache=True,
                     generator=torch.Generator("cuda").manual_seed(a.seed)).images[0]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    image.save(a.out)
    print(f"First frame saved: {a.out} ({perf_counter() - start:.1f} s total)", flush=True)


if __name__ == "__main__":
    main()
