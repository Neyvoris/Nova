# Nova

Nova is a local AI stack for one Windows PC with an ordinary NVIDIA GPU:

- **Text**: its own Rust + CUDA inference engine for **Qwen4-35B-A3B (Q8_0 GGUF)**. It runs the full
  59 GB model on a PC with 32 GB RAM and an 8 GB GPU. Hot experts live in VRAM, a RAM slab holds the
  rest of the cache, and misses stream from an NVMe SSD. It has speculative decoding (prompt lookup
  and a DFlash 2 drafter) and an OpenAI-compatible chat server.
- **Image**: Qwen Image 2.1 (generation and editing), streamed through 8 GB of VRAM.
- **Video**: Wan 2.2 I2V A14B (image-to-video, and text-to-video through Qwen4 → Qwen Image → Wan).
- **Glue**: a multimodal controller that gives the GPU to one model at a time, a live monitor, Hermes
  agent plugins, and Nova Desktop (Win32 chat app with a CAD studio built on Forma).

Nothing is downloaded or bundled: **you supply the model files**. The installer asks where they are.

> Nova was built and tested on one PC (RTX 4060 8 GB, i7-12700KF, 32 GB RAM, NVMe, Windows 11). The
> installer checks your PC against the minimum below. Other GPUs of compute capability 8.0+ are
> supported by the build, but have not been benchmarked.

## Requirements

| | Minimum | Tested |
|---|---|---|
| OS | Windows 10 2004 or Windows 11, x64 | Windows 11 23H2 |
| GPU | NVIDIA, **compute capability 8.0+** (RTX 30 / 40 / 50, A-series), **8 GB VRAM** | RTX 4060 8 GB |
| GPU driver | supports CUDA 12.1 or newer | 617.14 |
| RAM | **32 GB** (16 GB runs text only, slowly) | 32 GB |
| Disk | **NVMe SSD**: 60 GB for the text model, +30 GB image, +45 GB video, ~15 GB for Python environments | ADATA LEGEND 960 |
| CPU | x64 with AVX2 | i7-12700KF |

Why these numbers: the CUDA kernels use Ampere int8 tensor-core instructions (so RTX 20 and older
cannot run them), and the expert streaming reads several GB/s from the SSD (a SATA SSD or HDD works
but is much slower).

Software (the installer checks all of it and tells you what is missing):

- [Rust](https://rustup.rs) stable, `x86_64-pc-windows-msvc`
- [CUDA Toolkit 12.x](https://developer.nvidia.com/cuda-downloads) (tested 12.1)
- [Visual Studio Build Tools](https://visualstudio.microsoft.com/downloads/) with *Desktop development with C++*
  (CUDA 12.1–12.3 need the MSVC v14.3x toolset; the installer picks it)
- [Python 3.12+](https://www.python.org/downloads/) with `tokenizers`, `gguf`, `numpy` (the installer offers `pip install`)
- Optional, for image/video: [uv](https://docs.astral.sh/uv/) and git
- Optional: Hermes agent (for the Hermes plugins)

## Models

Put them in one folder (any drive, ideally the NVMe). Expected layout:

```
<models folder>\
  Qwen4-35B-A3B-Uncensored\Qwen4-35B-A3B-Uncensored-Q8_0.gguf      text (required)
  Qwen4-35B-A3B-Dflash2\model.safetensors                          DFlash 2 drafter (optional, modes dflash/auto)
  Qwen-Image-2.1-Uncensored-Omni-BF16\                             image (optional, diffusers layout)
  Wan2.2-I2V-A14B-Uncensored\                                      video (optional)
    Wan2.2_I2V_High_R1.safetensors, Wan2.2_I2V_Low_R1.safetensors, diffusers\ (T5, VAE, configs)
```

If your GGUF has another name, the installer searches the folder for `*Qwen4*35B*A3B*Q8_0*.gguf`. You
can also set any path by hand in `nova.config.json`.

## Install

```bat
git clone https://github.com/Neyvoris/Nova.git
cd Nova
Install-Nova.cmd
```

The installer:

1. checks Windows, RAM, CPU, GPU (VRAM, compute capability, driver), Rust, CUDA Toolkit, MSVC, Python,
   uv, git, Hermes;
2. **asks for your models folder** and checks which models are there and whether the drive is NVMe;
3. writes `nova.config.json` (this PC only, git-ignored);
4. offers to `pip install` the missing Python packages;
5. offers to build the engine (`tools\build-engine.ps1`, offline, 10–20 min). It compiles the CUDA
   kernels for **your** GPU (`sm_86`, `sm_89`, `sm_120`, …, read from `nvidia-smi`).

Options: `-ModelsDir D:\Models` (no question), `-Yes` (no questions), `-DryRun` (check and write the
config, no pip or build), `-CheckOnly` (writes nothing), `-SkipBuild`, `-Cpu`.

To move the models later, run `Install-Nova.cmd` again or edit `models_dir` in `nova.config.json`.
More detail: [docs/install.md](docs/install.md).

## Run

| | |
|---|---|
| `Start-Nova.cmd [off\|dflash\|auto]` | text engine + chat server on http://127.0.0.1:18790 (OpenAI API at `/v1`) and the monitor on http://127.0.0.1:8765 |
| `Stop-Nova.cmd` | stops it (saves the open chat first) |
| `Nova-Diagnostics.cmd` | read-only status |
| `Start-Nova-Multimodal.cmd` / `Stop-Nova-Multimodal.cmd` | text + image + video behind one controller, dashboard http://127.0.0.1:18800 |
| `Nova-Models.cmd` | menu: start, make images and videos, status, stop |
| `Omni-Prompt.cmd` | one image from a long prompt (drag an image onto it to edit that image) |
| `Wan-Chain.cmd`, `Wan-Animate.cmd` | text → video, or animate an existing image |
| `multimodal\Install-Nova-Hermes.cmd` | adds the Nova image/video plugins to Hermes and points its chat model at Nova |
| `Nova-Multimodal-Diagnostics.cmd -Tests`, `Nova-Video-Safe-Test.cmd` | model-free tests |
| `Nova-Video-Quick-Test.cmd`, `Nova-Video-Bench-V19-1.cmd`, `Nova-Video-Compare-V19-1.cmd` | video engine V19.1: quick 720x320x17 run, 720x320x49 benchmark, V18.1-vs-V19.1 comparison (load the model; ask before starting) |
| `Nova-Video-V19.5-Quality.cmd`, `-Balanced.cmd`, `-Fast.cmd`, `-Compare.cmd` | video engine V19.5, 960x960 with 129 frames (Fast has reduced quality); drop a picture on the file; run `Nova-Video-RIFE-Setup.cmd` first ([notes](docs/notes/VIDEO-ENGINE-V19-5.md)) |
| `Nova-Video-Progress-Demo.cmd` | the live video dashboard on simulated runs (no model) |

Modes: `off` = plain decoding, `dflash` = DFlash 2 speculative decoding, `auto` = prompt lookup +
DFlash 2, chosen per step by a cost model.

## How it works

[docs/how-it-works.md](docs/how-it-works.md) covers the text engine, the chat bridge and its latency
work, the monitor, the multimodal controller, the video engine, Hermes, and Nova Desktop. The
development notes of each optimisation round are in [docs/notes/](docs/notes/), and the full engine
environment-variable reference is in [docs/engine-reference.md](docs/engine-reference.md).

## Repository layout

```
src/            engine library: GGUF reader, Q8_0 kernels, Qwen4 forward (CPU + CUDA), speculation, Nova Desktop (src/bin)
native/         CUDA kernels (nova_cuda.cu), built by build.rs with NOVA_CUDA_ARCH
examples/       nova_serve (engine process used by the chat bridge), long_context (benchmark), probes
chat/           nova_chat.py: chat bridge, OpenAI-compatible API, tokenizer, snapshots, telemetry
monitor/        live monitor (Python stdlib server + one HTML page)
multimodal/     controller, image/video workers, Hermes plugins, tests
tools/          installer, config loader, launchers' PowerShell, Wan video engine, Qwen Image scripts
bench/          benchmark drivers and fake-engine tests (no model needed for the tests)
vendor/         vendored Rust crates and Forma CAD (offline build)
docs/           documentation
```

## License

AGPL-3.0-or-later (see [LICENSE](LICENSE)). Third-party code and its licenses:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The models are not part of this repository and
keep their own licenses.
