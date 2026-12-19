# How Nova works

```
 Hermes / any OpenAI client          Nova Desktop (Win32)           browser
            │                                 │                        │
            ▼                                 ▼                        ▼
  multimodal controller :18800  ──►  chat bridge :18790  ◄──── monitor :8765
  (GPU owner, job queue)             chat\nova_chat.py          monitor\server.py
     │            │                        │ stdin/stdout
     ▼            ▼                        ▼
 image worker  video worker          nova_serve.exe (Rust + CUDA engine)
 (Qwen Image)  (Wan 2.2, tools\wan_*)       │
                                            ▼
                     GGUF on NVMe ─► RAM slab cache ─► VRAM expert cache
```

There is only one 8 GB GPU, so only one big model holds it at a time. The controller decides which
one.

## 1. Text engine (`src/`, `native/`, `examples/nova_serve.rs`)

**Model.** Qwen4-35B-A3B in GGUF Q8_0 (`qwen4exp` architecture). It has 40 blocks: 30 Gated DeltaNet
(linear attention) and 10 sparse-attention blocks. Each block has 256 routed experts (top 8 per token),
plus shared experts and per-layer embeddings. The file is ~59 GB, and about 34 GB of that is experts.
Weights are used as Q8_0 as they are, never requantized, and no expert is ever dropped.

**Reading the file.** `src/gguf.rs` indexes tensors by checked, aligned offsets and does not load the
payloads. `src/weights.rs` reads them with unbuffered, positioned reads on a pool of I/O threads.

**Three-tier expert cache.**

1. *VRAM*: the dense weights plus the experts used most often. Placement is by measured frequency
   (`NOVA_GPU_HOT`), held in a slab allocator so the driver does not round every expert up to 2 MiB.
   Unused hot experts can be lent out and given back (`NOVA_VRAM_LENDING`).
2. *RAM slab*: page-locked memory sized from free RAM. The OS keeps 3.5 GiB. Uploads to VRAM go on a
   separate CUDA stream straight from the slab.
3. *NVMe*: a miss is read from the SSD. The next blocks' experts are prefetched in the background
   (`NOVA_PREFETCH_AHEAD`, adaptive prefetch).

When other programs take RAM, the slab parks slots and restores them later. The engine runs at
above-normal priority so busy programs do not stall its worker pool.

**Forward pass** (`src/qwen4/forward*.rs`, `native/nova_cuda.cu`). DeltaNet uses a fused GPU mixer.
Projections and experts use int8 tensor-core GEMMs (`mma.sync m16n8k32`, so Ampere or newer). Prompts
are processed in GPU tiles (batched prefill) with experts grouped across tokens. Decode uses CUDA graphs
for the fixed part of each step.

**Speculative decoding** (`src/spec.rs`, `src/qwen4/forward/dflash.rs`). A pass verifies several
proposed tokens at once (1–9 lanes, exact lane kernels). When a draft is rejected, a DeltaNet journal
replays the accepted part. There are two draft sources:

- *prompt lookup*: suffix matching against the prompt and the output so far. This is cheap and wins on
  code.
- *DFlash 2*: a small drafter on the GPU that reads hidden states of blocks 20/24/28/32/36.

A request-local cost model (Round 10.3) measures the real cost of a plain step and of a verify pass. It
only drafts when the expected tokens per millisecond beat plain decoding. Modes: `off`, `dflash`,
`auto`.

**Process protocol.** `nova_serve.exe` is driven by the bridge over stdin/stdout with token IDs and
simple commands (generate, cancel, snapshot save/load, `checkpoint`, `rewind`). It prints `key=value`
telemetry lines.

Measured on the tested PC: about 18.5 tok/s decode at 26K context (r8), and 15–19 tok/s from 4K to 64K.
Context up to 128K. See `docs/notes/` and `docs/long-context-benchmark.md`.

## 2. Chat bridge (`chat/nova_chat.py`)

- Builds the tokenizer from the GGUF metadata once (`chat\tokenizer.json`), then applies the Qwen chat
  template, tool calls and thinking blocks.
- Serves an **OpenAI-compatible API** (`/v1/chat/completions`, `/v1/models`, streaming) on
  `127.0.0.1:18790`, plus `/health`, `/metrics`, `/nova/stop`, `/nova/prepare`.
- **Prefix reuse.** The engine keeps the KV/DeltaNet state of the current conversation. The bridge
  feeds only the new tokens, so a new turn costs only its own text.
- **Snapshots.** Conversations are saved to `chat\states\` when idle and on stop, and restored on the
  next start (`NOVA_CHAT_SNAP_*`).
- **Images and video frames** go through the vision encoder (`src/vision.rs`). Media is cached in
  `chat\media\`.
- **Off switch.** While `chat\NOVA_OFF` exists, nothing can start the model.

### First-token latency (Round 10.4, `docs/notes/LATENCY.md`)

- *In-memory checkpoints* at every turn boundary. A retry, an edited message, a new chat with the same
  system prompt or a background agent request rewinds to the closest checkpoint instead of re-reading
  everything.
- *Priority lock.* User turns go before background requests (such as Hermes' self-review), and a waiting
  user turn preempts a background one. The main chat is restored afterwards.
- *Non-blocking prepare* replaces the old blocking 3000-token warm-up. Requests that arrive while the
  model loads wait instead of failing.
- *Telemetry.* Every request records queue wait, load, prefill, first token and decode
  (`chat\logs\request_metrics.jsonl`). The monitor shows them in the "First-token latency" card.

### Exact context cache and prefill (Round 11–15, `docs/notes/ROUND15-AUDIT.md`)

- *Prompt-end checkpoint.* While a new prompt is read, the engine also keeps a checkpoint at the end of
  the last user/tool turn. If the client sends the model's reply back in another form (reasoning
  dropped, tool call re-serialised), only that reply is read again.
- *Multi-point snapshots.* A saved chat keeps up to four checkpoints inside it; the bridge restores the
  longest one whose text and tokens are an exact prefix of the new prompt. Recurrent (DeltaNet) state is
  never cut: every point is a full copy taken at that position.
- *Per-piece prefill.* Each piece of a prompt picks the small-batch or the tile path by its own length.
- *Response modes.* `fast` / `balanced` / `deep` (`POST /nova/mode`): only the default for hidden
  reasoning changes; a client's explicit choice always wins.
- *Engine profile.* `chat\states\meta\engine-profile.json`; after a model swap the bridge logs what
  changed.

## 3. Monitor (`monitor/`)

A Python standard-library server with one HTML page on http://127.0.0.1:8765. It shows GPU load, VRAM,
temperature and power (via `nvidia-smi`), CPU, RAM, the engine's SSD reads, the live request (prefill
and decode speed, token timing, cache hits) and the request history. `ssd-temp-log.ps1` (run as admin)
adds SSD temperature.

## 4. Multimodal controller (`multimodal/`)

See also [multimodal/README.md](../multimodal/README.md).

- `controller.py` on `:18800` owns the GPU and runs a job queue for `text`, `image`, `video` and
  `text-to-video`, with a dashboard at http://127.0.0.1:18800.
- It also passes chat requests through to the bridge on `/v1`. After `idle_unload_seconds` (default 60)
  it unloads Qwen4 and loads it again on the next message.
- For a media job, it first asks Qwen4 for the generation prompts if needed, then stops Qwen4 (the chat
  is saved). It then starts the worker in its own `uv` environment (`workers\image_worker.py`,
  `workers\video_worker.py`), reports stages and steps, and gives the GPU back to Qwen4 afterwards.
- Cancel works through a cancel file, then a kill after a grace period. An out-of-memory error or a
  crash gets one retry in a fresh process. `video_guard.py` adds heartbeat and stall detection and a
  crash-loop guard.
- Results go to `outputs\multimodal\media\<day>\` with an index in `media.jsonl`.

**Image (Qwen Image 2.1).** The Qwen3-VL text encoder (17 GB) streams to the GPU two blocks at a time
and is then freed. The 14 GB transformer streams block by block on a side CUDA stream, and the VAE
runs tiled. An optional 4-step Turbo LoRA is supported.

**Text-to-video.** Qwen4 turns the request into a first-frame scene and a motion prompt. Qwen Image
paints the first frame, and Wan animates it.

## 5. Video engine (`tools/wan_*.py`)

Wan 2.2 I2V A14B is two 14.5 GB FP8 experts: a high-noise expert, then a low-noise one. On 8 GB of VRAM:

- `wan_text.py`: T5 encoder streamed block by block, with an embedding cache (the old path peaked at
  10.7 GB).
- `wan_blocks.py`: chunked transformer blocks that cut activation memory.
- `wan_stream.py`: block weight streamer (diffusers group offload by default, custom streamer optional).
- `wan_attention.py`: memory-efficient attention picked automatically.
- `wan_vram.py`: a VRAM plan with a hard cap of `min(7.0 GB, free - 0.5 GB)`, so Windows never falls
  back to slow shared memory.
- `wan_telemetry.py`, `wan_diag.py`, `wan_bench.py`: heartbeat, diagnostics, and a benchmark that is a
  dry run by default.

Estimates (not measured): 480p, 81 frames ≈ 6–7 min of denoising; 720p, 81 frames ≈ 26 min. Details are
in `docs/notes/VIDEO-*.md`.

## 6. Hermes integration (`multimodal/hermes/`)

`Install-Nova-Hermes.cmd` copies two `nova-local` plugins (`image_gen`, `video_gen`) into Hermes. It
edits `config.yaml` with comments kept and makes a backup first. It points Hermes' chat model at Nova
(`http://127.0.0.1:18800/v1`). Hermes' `image_generate` / `video_generate` tools then create controller
jobs, and `nova_media` lists earlier results. Hermes must be closed while installing, because it locks
its config. `--remove` restores the backup.

## 7. Nova Desktop (`src/bin/nova-desktop.rs`)

A native Win32 app (Segoe UI, GDI, DPI-aware):

- **Chat**: streams from the bridge, keeps up to six drafts, and starts the bridge if it is not running.
- **3D Studio**: Forma CAD, linked statically from `vendor/forma`. It builds parts from typed
  dimensions or from a chat description and exports STL, 3MF and GLB to `%LOCALAPPDATA%\Nova\Forma\Exports`.
- **Monitor** and **Settings**.

Shortcuts: F1–F5 switch sections, Ctrl+N opens a new draft.

## Tests that need no model

| Command | What |
|---|---|
| `python -m unittest discover -s multimodal\tests` | controller, recovery, stall detection, retry rules (fake bridge and workers) |
| `bench\latency\Run-Latency-Tests.cmd` | chat bridge latency logic against a fake engine |
| `python bench\r10fix\bridge_test.py` | bridge lifecycle against a fake engine |
| `Nova-Video-Safe-Test.cmd` | video engine modules on tiny random weights |
| `tools\build-engine.ps1 -Check` | type-checks the engine and compiles the CUDA kernels |
