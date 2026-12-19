# Nova

Nova is an inference engine for **Qwen4-35B-A3B Q8_0** GGUF models (`qwen4exp`
architecture), written in Rust with a native CUDA backend. It runs the full Q8_0
model on an ordinary PC whose RAM and VRAM are smaller than the model. Expert
weights are streamed from an NVMe SSD and held in a RAM slab cache and a VRAM
expert cache.

It is built from scratch. It does not use llama.cpp or any other inference
runtime, and it does not download anything at runtime.

> **Status: early.** Nova is a library plus a benchmark harness
> (`long_context`). It reads **GGUF token IDs**, not text. It has no tokenizer,
> chat interface or HTTP server yet. See [Running](#running).

## Features

- GGUF v3 reader. Tensors are located by checked, aligned offsets, and payloads
  are read only when needed.
- Full `qwen4exp` forward pass: 40 blocks (30 Gated DeltaNet + 10 sparse
  attention layers), 256 routed experts with top-8 routing, shared experts, and
  per-layer embeddings. Q8_0 weights are not requantized and experts are never
  dropped.
- **SSD expert streaming**: unbuffered positioned reads on a pool of I/O
  threads, with prefetch, into a RAM expert slab sized from the memory that is
  free.
- **CUDA backend** (`--features cuda`, `native/nova_cuda.cu`, `sm_89`): VRAM
  weight and expert cache, GPU projections, fused DeltaNet mixer, optional CUDA
  attention, and GPU tiles for batched prompt processing (prefill).
- CPU-only build. The same code runs without CUDA, only slower.
- Benchmark harness that reports per-phase throughput, p50/p95 latency, expert
  cache hits and misses, SSD bytes read, KV and VRAM use, and a profile
  breakdown. It can also save the final logits for quality (KL) checks.
- Local live monitor that shows GPU, CPU, RAM, the engine's SSD reads, SSD
  temperature and benchmark progress in the browser.

## Tested hardware

All numbers in this README were measured on this one PC:

| Component | Spec |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4060, 8 GB VRAM |
| CPU | Intel Core i7-12700KF |
| RAM | 32 GB |
| Model drive | ADATA LEGEND 960 NVMe SSD |
| OS | Windows 11 |
| Toolchain | Rust stable (MSVC target), MSVC 14.32, CUDA Toolkit 12.1 |

## Requirements

- **Windows 11** (x64). The CUDA backend builds only for
  `x86_64-pc-windows-msvc`.
- **NVIDIA GPU** with a driver that supports CUDA 12.x. The kernels are compiled
  for `sm_89` (Ada, RTX 40 series). Other GPU generations need a change to
  `--gpu-architecture` in `build.rs`.
- **CUDA Toolkit 12.x** (tested with 12.1), with `CUDA_PATH` set. You need it to
  build. To run, you need `cudart64_12.dll`.
- **Visual Studio Build Tools 2022** with the **MSVC v14.32** toolset (C++ x64
  build tools). CUDA 12.1 rejects newer MSVC versions. On the tested PC the
  14.32 toolset is installed inside a Visual Studio install and selected with
  `vcvars64.bat -vcvars_ver=14.32`.
- **Rust** (stable, `x86_64-pc-windows-msvc` toolchain).
- **NVMe SSD** strongly recommended for the model file. Decode speed is limited
  by SSD read speed.
- **Disk space:** about **60 GB** for the model (the tested file is
  59,402,710,592 bytes), plus a few GB for the build.
- **RAM:** 32 GB tested. The engine keeps 3.5 GiB free for the OS by default.
- Python 3 (standard library only) for the optional monitor.

## Getting the model

Nova does **not** include or download a model. Supply your own Qwen4-35B-A3B
**Q8_0** GGUF. The tested file was named:

```
Qwen4-35B-A3B-Uncensored-Q8_0.gguf
```

Nothing in the code depends on the filename. The model path is a command-line
argument. The file must be a GGUF v3 of the `qwen4exp` architecture with Q8_0
weights. Keep it on the fastest NVMe drive you have.

## Building

All dependencies are vendored (`vendor/`, `.cargo/config.toml`), so the build
runs offline.

Open a **Command Prompt** and load the MSVC 14.32 environment. Adjust the path
to where your Visual Studio or Build Tools are installed:

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.32
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1"
cd /d <path-to-Nova>
set "CARGO_TARGET_DIR=%CD%\target\engine-fast"
cargo build --release --example long_context --features cuda --locked --offline
```

The binary is written to:

```
target\engine-fast\release\examples\long_context.exe
```

For a CPU-only build, leave out `--features cuda`. You then don't need MSVC
14.32 or CUDA.

Tests (the full-model tests are `#[ignore]`d and run one at a time):

```bat
cargo test --release --lib --locked --offline
cargo test --lib --features cuda --locked --offline qwen4::forward:: -- --ignored --test-threads=1
```

## Running

`long_context` runs a prefill over a prompt and then decodes a fixed list of
tokens. It prints measurements for each phase.

```
long_context <model.gguf> <prompt.ids> <decode.ids> <rounds> <ram-weight-cache-MiB>
```

| Argument | Meaning |
| --- | --- |
| `model.gguf` | Path to the Q8_0 GGUF |
| `prompt.ids` | Text file of GGUF token IDs separated by whitespace (decimal) |
| `decode.ids` | Token IDs fed one at a time in the decode phase |
| `rounds` | Number of rounds. Round 2 and later reuse the warm caches after `reset()` |
| `ram-weight-cache-MiB` | RAM cache for non-expert weights, in MiB |

Nova has no tokenizer. Create the `.ids` files with any tokenizer for this
model, for example the tokenizer of the original Hugging Face checkpoint or the
llama.cpp tokenize tool.

The configuration used for the prefill results below:

```bat
set NOVA_CUDA_BUDGET_MIB=6400
set NOVA_PARALLEL_ATTENTION=1
set NOVA_PARALLEL_OUTPUT=1
set NOVA_GROUPED_PREFILL=1
set NOVA_BATCHED_PREFILL=1
target\engine-fast\release\examples\long_context.exe D:\models\Qwen4-35B-A3B-Uncensored-Q8_0.gguf prompt.ids decode.ids 1 512
```

Output is one `key=value` line per phase (`prefill`, `first_logits`,
`decode`), for example `tokens_per_second`, `p50_ms`, `p95_ms`,
`expert_hits`, `expert_misses`, `expert_read_bytes` and `vram_weight_bytes`.
Progress is printed to stderr every 128 tokens.

With `NOVA_BENCH_KEEP_PREFIX=1` and `rounds = 1`, the process keeps the
prefilled context. It then reads lines of token IDs from stdin, prints
`status=ready position=… next_id=…` after each line, and exits on `quit`.

## Environment variables

All variables are optional. "Set" means the variable is present with any value.

| Variable | Default | Effect |
| --- | --- | --- |
| `NOVA_THREADS` | half the logical cores, max 8 | Compute worker threads (1-64) |
| `NOVA_EXPERT_CACHE_MIB` | free RAM - 3584 MiB (min 256) | Size of the RAM expert slab cache |
| `NOVA_IO_THREADS` | `8` | SSD reader threads for experts (1-32) |
| `NOVA_READ_PIECES` | `1` | Pieces each expert read is split into (1-16) |
| `NOVA_PREFETCH` | on | `0` disables expert prefetch |
| `NOVA_CUDA_BUDGET_MIB` | `5120` | VRAM weight budget (`long_context`, CUDA build). 1024 MiB is always kept in reserve |
| `NOVA_VRAM_UPLOAD_MIB` | `96` | Limit on routed-expert uploads to VRAM per token |
| `NOVA_CUDA_ATTENTION` | off | `1` runs attention on the GPU |
| `NOVA_PARALLEL_ATTENTION` | off | `1` runs attention in parallel on the CPU |
| `NOVA_PACKED_QSA` | on | `0` disables the packed sparse-attention scoring |
| `NOVA_PARALLEL_OUTPUT` | off | `1` computes the output (vocab) projection in parallel |
| `NOVA_OUTPUT_RAM_MIB` | `0` | Limit for keeping the output projection weights in RAM |
| `NOVA_BATCHED_PREFILL` | off | `1` turns on batched prompt processing |
| `NOVA_GROUPED_PREFILL` | off | `1` groups routed experts across prompt tokens |
| `NOVA_GPU_PREFILL` | on | `0` turns off GPU prefill tiles (for A/B tests) |
| `NOVA_CPU_DELTA` | unset | If set, DeltaNet layers run on the CPU |
| `NOVA_NO_FUSED_MIXER` | unset | If set, the fused GPU DeltaNet mixer is turned off |
| `NOVA_BENCH_KEEP_PREFIX` | off | `1` keeps the prompt and accepts token IDs on stdin (`long_context`) |
| `NOVA_BENCH_LOGITS_DIR` | unset | Folder where `logits-<round>.f32le` is written (`long_context`) |
| `NOVA_CHECKPOINTS` | `4` | In-memory checkpoints kept by `nova_serve` (earliest + newest; `0` turns all checkpoints off) |
| `NOVA_PROMPT_CHECKPOINT` | on | `0`: no checkpoint at the end of the last user/tool turn inside a new prompt (Round 11) |
| `NOVA_PROMPT_CHECKPOINT_MIN` | `256` | Prompt-end checkpoints only at positions ≥ this |
| `NOVA_SNAPSHOT_POINTS` | `4` | Checkpoints stored inside a saved snapshot (`load <file> <pos>` restores one exactly); `0` = whole snapshots only |
| `NOVA_PREFILL_PIECEWISE` | on | `0`: one prefill path for the whole prompt instead of choosing per piece (Round 12) |
| `NOVA_INCREMENTAL_PREFILL` | unset | `auto` = short-prompt threshold from measured costs; a number = fixed threshold; `0` = never |
| `NOVA_PIN_ATTENTION` | off | `1` page-locks the packed K/V rows uploaded for GPU decode attention (experimental, Round 15) |
| `NOVA_MONITOR_PORT` | `8765` | Monitor server port |
| `NOVA_MONITOR_HZ` | `10` | Monitor sample rate |

Build-time: `CUDA_PATH` must point at the CUDA Toolkit when you build with
`--features cuda`.

## Live monitor

`monitor\` contains a local dashboard: a Python server that uses only the
standard library, plus one HTML page.

- `Start-Monitor.cmd` starts the server (`run-server.cmd` restarts it if it
  exits) and opens http://127.0.0.1:8765.
- `Start-SSD-Logger-Admin.cmd` asks for admin rights and runs
  `ssd-temp-log.ps1`, which logs disk temperatures once per second. Windows
  reports disk temperatures only to administrators.

The dashboard shows GPU load, VRAM, temperature and power (from
`nvidia-smi`), CPU, RAM, SSD read rate and temperature for `long_context.exe`,
and progress parsed from benchmark logs in `monitor\runs\*.log`. The server
listens on localhost only.

> Before release: `run-server.cmd` contains a hard-coded `python.exe` path, and
> `server.py` contains a hard-coded scratch folder path. Both must be made
> portable, for example by calling `python` from PATH and using `%TEMP%`.
> `Start-Monitor.cmd` always opens port 8765, even when `NOVA_MONITOR_PORT` is
> set.

## Benchmarks

**Measured on the tested PC above** (RTX 4060 8 GB, 32 GB RAM, ADATA LEGEND 960)
with `Qwen4-35B-A3B-Uncensored-Q8_0.gguf`. Expect different numbers on other
hardware, especially with a different SSD. Speeds drop when the SSD throttles
from heat, so let the drive cool before you benchmark.

| Test | Result |
| --- | --- |
| Decode, short context, warm | 17-18 tok/s (peaks 19-20) |
| Decode, short context, overall | 15.0 tok/s |
| Decode at 4k context | 15.3 tok/s |
| Prefill, 512-token prompt | 24.9 tok/s |
| Prefill, 4k-token prompt | 24.6 tok/s (164 s); was 11.5 tok/s before GPU prompt tiles |

Decode is limited by SSD read speed. Prefill is still being optimized; the
target is 500-1000 tok/s.

Quality checks against the reference path, using the same token IDs:

- Decode: same tokens, KL ≤ 1.6e-7.
- Prefill tiles: same top-10 tokens, maximum logit difference 9e-6,
  KL 1.6e-12.

## License

Nova is licensed under the **GNU Affero General Public License v3.0 or later**
(AGPL-3.0-or-later). See [`LICENSE`](LICENSE).

The repository also contains `nova-desktop`, a separate Win32 desktop
application. It statically links Forma (`forma-core` 0.4.5, GPL-3.0-or-later).
See `THIRD_PARTY_NOTICES.md`. `forma-core` is a Windows dependency of the whole
`nova-engine` crate, so it is also built when you build `long_context`.
GPL-3.0 and AGPL-3.0 are compatible and may be combined (GPLv3 section 13).
Any binary you distribute must meet the terms of both licenses, including
providing the corresponding source.

The model weights are not part of Nova. They are covered by their own license.
