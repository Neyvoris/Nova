# Installing Nova on another PC

## 1. Prepare the PC

Install these first. Each is a normal installer with default options:

1. **NVIDIA driver**: a current Game Ready or Studio driver (it must support CUDA 12.1+).
2. **Visual Studio Build Tools** (or Visual Studio) with the workload *Desktop development with C++*.
   If you use CUDA 12.1–12.3, also tick *MSVC v143 – VS 2022 C++ x64/x86 build tools (v14.3x)* under
   *Individual components*. Newer compilers are refused by those CUDA versions.
3. **CUDA Toolkit 12.x**. Tested with 12.1. RTX 50 series cards need 12.8 or newer.
4. **Rust**: run `rustup-init.exe` from https://rustup.rs and keep the default `x86_64-pc-windows-msvc`.
5. **Python 3.12** from python.org. Tick *Add python.exe to PATH*, or rely on the `py` launcher.
6. For image and video: **uv** (`winget install astral-sh.uv`) and **git** (`winget install Git.Git`).

Open a **new** terminal after installing these, so PATH is fresh.

## 2. Get the code and the models

```bat
git clone https://github.com/Neyvoris/Nova.git C:\Nova
```

Copy or download your model files into one folder, for example `D:\Models`. The layout is in the
[README](../README.md#models). Put the folder on an NVMe SSD: the text engine streams experts from it
on every token.

## 3. Run the installer

Double-click `Install-Nova.cmd`, or from a terminal:

```bat
cd C:\Nova
Install-Nova.cmd
```

It prints one line per check (`OK`, `WARN`, `MISSING`, `FAIL`), then asks:

```
Where are your models? Give the folder that contains, for example,
  Qwen4-35B-A3B-Uncensored\Qwen4-35B-A3B-Uncensored-Q8_0.gguf
Models folder (e.g. D:\Models): D:\Models
```

You can paste the path with or without quotes. Then it saves `nova.config.json`, offers to install the
Python packages and to build the engine. Run it again any time. It shows the last folder as the
default.

Unattended install: `Install-Nova.cmd -ModelsDir D:\Models -Yes`.

### What each result means

| Line | If it is not OK |
|---|---|
| NVIDIA GPU / VRAM | Nova needs compute capability 8.0+ and 8 GB VRAM. Older or smaller GPUs cannot run the CUDA engine. |
| GPU driver | Update the driver. The toolkit must not be newer than the CUDA version the driver reports. |
| CUDA arch | If your CUDA Toolkit is older than your GPU, Nova builds PTX and the driver compiles it on the first start (slow first start). Install a newer toolkit to avoid that. |
| MSVC | `-allow-unsupported-compiler` is added when no supported toolset is installed. If the build then fails, install the v14.3x toolset. |
| Model drive | SATA, USB or HDD drives work but decode much slower. |
| Python packages | `pip install --user tokenizers gguf numpy` |

## 4. Build (if you skipped it)

```bat
powershell -ExecutionPolicy Bypass -File tools\build-engine.ps1
```

The result is `target\engine\release\examples\nova_serve.exe` (plus `long_context.exe`), and
`target\engine\release\nova-desktop.exe`. The build is offline: every Rust dependency is in `vendor\`.
`-Check` only type-checks. `-Cpu` builds without CUDA (library, benchmark and desktop app; the chat
engine needs CUDA).

## 5. Start

`Start-Nova.cmd` loads the model. The first start builds `chat\tokenizer.json` from the GGUF. When
the window says *Готово / ready*, the chat API is at `http://127.0.0.1:18790/v1` (OpenAI-compatible) and
the monitor is at http://127.0.0.1:8765.

## The configuration file

`nova.config.json` is written by the installer and is **not** in git (see
[nova.config.example.json](../nova.config.example.json)):

| Key | Used by |
|---|---|
| `models_dir` | default location of every model below |
| `text_model`, `dflash_model` | Start-Nova, chat bridge, benchmarks |
| `image_model`, `video_model` | image worker, Qwen Image scripts, Wan video engine |
| `python`, `uv` | every launcher |
| `engine_dir` | where Start-Nova looks for `nova_serve.exe` |
| `cuda_path`, `cuda_arch`, `nvcc_flags`, `vcvars`, `vcvars_ver` | build-engine.ps1 |

The launchers load it through `tools\nova-config.ps1` (PowerShell) and `tools\nova-env.cmd` (cmd), and
export `NOVA_MODELS_DIR`, `NOVA_MODEL`, `NOVA_DFLASH_MODEL`, `QWEN_IMAGE_ROOT`, `WAN_ROOT`, `NOVA_PYTHON`.
An environment variable set before a launcher overrides the file. Python scripts started by hand read
`NOVA_MODELS_DIR` or, without it, `nova.config.json`.

## Uninstall

Delete the Nova folder. Nova writes outside it only to `%LOCALAPPDATA%\Nova` (CAD exports) and, if you
installed the Hermes plugins, to the Hermes folder (`multimodal\Install-Nova-Hermes.cmd --remove`
undoes that and restores the config backup).
