# Nova video engine V16–V18 — completion and verification

## Scope

Claude's partial implementation was preserved. The V15 backup
`backup-video-v15-pre-v16-2026-12-20` includes the original monitor
server, controller, and both HTML pages. The Qwen text engine was not
changed as part of this follow-up.

## Existing work inspected

- `tools/wan_live.py`: shared live status, process identity checks, heartbeat
  classification, stage-based ETA.
- `tools/wan_telemetry.py`: nested stage stack and lifecycle, live heartbeat.
- `tools/wan_console.py`, `wan_bench.py`, `wan_demo.py`: same-terminal
  dashboard and simulated demo.
- `tools/wan_memory.py`, `wan_residency.py`, `wan_autotune.py`, `wan_vae.py`:
  memory assessment, adaptive residency and VAE planning. These changes
  require real GPU validation. The slow Sage run coincided with unusually high
  system RAM and shared GPU memory. The logs do not establish that Sage alone
  caused the slowdown or independently prove a particular paging mechanism.

## Monitor integration completed

- `monitor/server.py`: GET /api/video and GET /wan_live_card.js.
- `monitor/index.html`: mounts the live video card in the existing monitor.
- `multimodal/controller.py`: GET /v1/video/live and GET /wan_live_card.js.
- `multimodal/monitor.html`: mounts the same video card in the existing media
  dashboard.
- Both servers read the same `wan_live.read_status()` data source, so no
  Hermes job is needed for a standalone benchmark to be visible.

Restart an already running monitor server to load its new route. This
follow-up did not restart a running Nova service or run a model.

## Verified without loading model weights

- Python syntax checks on changed server, controller, telemetry, console,
  demo, benchmark, video and memory modules: passed.
- JavaScript syntax check on wan_live_card.js: passed.
- New `tools/selftest/test_video_v16_v18.py`: 5/5 passed, including nested
  VAE/denoising stages, narrow-terminal rendering, memory budget,
  stale/reused PID handling, and both HTTP endpoints with active demo and
  idle data.
- Existing `test_video_guard.py`: 9/9 passed.
- Model-free accelerated demo: completed, stage transitions visible,
  reaches 100% only on completion. The execution environment captures
  output as plain text; interactive Windows Terminal rendering was not
  independently visually inspected.
- Full multimodal test suite was started but stopped while waiting for
  results. No claim of a full regression pass.

## Next checks

From the Nova directory: run `Nova-Video-Progress-Demo.cmd` to see the
interactive dashboard. Open the existing Nova Monitor alongside the demo.
Run `Nova-Video-Bench-V18.cmd` and choose QUICK when ready for a real
GPU benchmark. Historical reference: V15 Auto Fast 173.9 seconds at
832x480, 49 frames. No new performance measurements were taken.

Obsidian was not edited in this follow-up because it is outside the
writable Nova workspace. This project document records the completion.

## V18.1 — CUDA OOM correction (2026-12-20)

Real run 20261220-014702 failed in diffusion step 4, immediately after
the low expert promoted six 0.356-GiB blocks (2.14 GiB). The failure
requested 398 MiB; 5.17 GiB allocated and 1.02 GiB reserved but unused
under the 6.44-GiB allocator cap. Auto now defaults to zero resident
blocks (same proven two-slot streaming configuration). Explicit
adaptive residency remains experimental, uses current pressure and
reserved peak, advances at most one block with a one-block cap for
V2, and starts the low expert with zero residency. New model-free
OOM regression test passed. The patched GPU run is not yet verified.
