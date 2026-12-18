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
"""Manual, standalone low-VRAM test. No Nova server or Hermes required."""
import os
import subprocess
from uuid import uuid4
from pathlib import Path
from time import perf_counter, strftime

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


def prompt_from_launcher(label):
    """Omni-Prompt.cmd writes the prompt to a text file (no length limit); otherwise ask in the console."""
    path = os.environ.get("NOVA_OMNI_PROMPT_FILE")
    if path:
        text = Path(path).read_text(encoding="utf-8-sig").strip()
        print(f"Prompt from {path}: {len(text)} characters, {len(text.split())} words")
        return text
    from prompt_input import ask
    return ask(label)


def size():
    return int(os.environ.get("NOVA_OMNI_SIZE") or 512)


def edit_options():
    from PIL import Image, ImageOps

    source = os.environ.get("NOVA_OMNI_INPUT")
    if not source:
        source = subprocess.check_output([
            "powershell.exe", "-NoProfile", "-STA", "-Command",
            r"""
            Add-Type -AssemblyName System.Windows.Forms
            $dialog = New-Object System.Windows.Forms.OpenFileDialog
            $dialog.Filter = 'Images|*.jpg;*.jpeg;*.png;*.webp'
            if ($dialog.ShowDialog() -eq 'OK') {
                [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
                [Console]::Write($dialog.FileName)
            }
            """
        ], encoding="utf-8")
    if not source:
        raise SystemExit(0)
    with Image.open(source) as original:
        reference = ImageOps.exif_transpose(original).convert("RGBA")
    print("Selected:", source)
    prompt = prompt_from_launcher("What should change? (Enter to cancel)")
    if not prompt:
        raise SystemExit(0)
    return dict(prompt=prompt, image=[reference], output_resolution=size())


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    editing = os.environ.get("NOVA_OMNI_EDIT") == "1"
    options = edit_options() if editing else dict(
        prompt=prompt_from_launcher("Prompt (Enter for a test photo)") or (
            "A bright red vintage car parked beside a turquoise coastal cafe at sunset, "
            "warm reflections, cinematic 35mm photograph, detailed chrome wheels"
        ), width=size(), height=size()
    )
    import torch
    from diffusers import QwenImage21Pipeline, FlowMatchEulerDiscreteScheduler

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check PyTorch and NVIDIA driver.")
    if not ADAPTER.is_file():
        raise FileNotFoundError(ADAPTER)
    print(torch.cuda.get_device_name(), " | 512 resolution | Turbo 4 steps")
    start = perf_counter()
    pipe = QwenImage21Pipeline.from_pretrained(
        str(ROOT), torch_dtype=torch.bfloat16, local_files_only=True,
        low_cpu_mem_usage=True,
    )
    pipe.load_lora_weights(str(ADAPTER.parent), weight_name=ADAPTER.name,
                           adapter_name="turbo", local_files_only=True)
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
        pipe.scheduler.config, shift_terminal=None
    )
    pipe.enable_sequential_cpu_offload()
    ready = perf_counter()
    print(f"Setup: {ready-start:.1f} s", flush=True)
    with torch.inference_mode():
        image = pipe(**options, num_inference_steps=4,
                     true_cfg_scale=1.0, use_kv_cache=True,
                     generator=torch.Generator("cuda").manual_seed(42)).images[0]
    out = Path(__file__).resolve().parents[1] / "outputs" / "omni"
    out.mkdir(parents=True, exist_ok=True)
    prefix = "edit" if editing else "omni"
    path = out / f"{prefix}-{strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}.png"
    image.save(path)
    print(f"Generation: {perf_counter()-ready:.1f} s | Saved: {path}")
    os.startfile(path)


if __name__ == "__main__":
    main()
