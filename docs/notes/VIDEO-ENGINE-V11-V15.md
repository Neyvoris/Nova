# Nova video engine — Round V11–V15 (2026-12-19)

Wan 2.2 I2V A14B Uncensored (rzgar High_R1 + Low_R1, FP8 as published) + LightX2V 4 steps,
RTX 4060 8 GB, i7-12700KF, 32 GB RAM. Checkpoints, frames, resolution and the 4 LightX2V steps are
unchanged. **No model, video generation or GPU benchmark was run for this round**; everything below
that says MEASURED comes from Mark's runs of 2026-12-19 (bench folders 224004, 225158, 230735, 231306).
Backup of every changed source: `backup-video-v11-v15-2026-12-19\`.

## 1. What the existing results show (MEASURED, 832x480x49 unless noted)

| Config | Total s | Saved vs optimized | SSIM* | Video PSNR* | Latent cos* |
|---|---:|---:|---:|---:|---:|
| optimized (exact reference) | 261.9 | – | – | – | – |
| optimized + custom streaming | 247.6 | 5.5 % | 1.000000 | identical | 1.000000 (bit-identical latents) |
| + cuDNN attention | 229.8 | 12.3 % | 0.971231 | 32.13 dB | 0.998606 |
| + cuDNN + FP8 matmul | 202.2 | 22.8 % | 0.967153 | 30.53 dB | 0.997696 |

\* Recomputed tonight from the saved videos/latents by the new report code (luma SSIM, Gaussian σ 1.5).
Mark's numbers (SSIM 0.977816 / PSNR 33.72 dB) were measured with a different tool or reference; both are
valid for their method.

Findings:

1. **cuDNN attention alone moves the video as much as FP8 does** (PSNR 32.1 dB vs 30.5 dB). cuDNN is the
   same algorithm with a different summation order; 40 blocks x 4 steps of a diffusion sampler amplify
   that. So "SSIM vs optimized" mostly measures sampling divergence, not quality loss. A fair quality
   check needs a visual review or several seeds, not one reference video.
2. **The high-noise expert never left RAM at the swap** (both engines). Logs: RAM 26.6 GB at "freeing
   high-noise expert", then 31.3–31.6 of 31.8 GB during the low steps, back to 10–13 GB only after the
   last step. Cause: diffusers' loop keeps `current_model` pointing at the high expert until step 3
   starts, and the module graph has reference cycles (chunked-block bound methods, diffusers hook
   registries), so reference counting never frees it and no full GC ran before the end. Fixed (§3).
3. Per block (detailed profile, 160 blocks): self-attention 676 → 547 (custom) → 489 ms (cuDNN),
   FFN 247 → 168 ms with FP8, cross-attention ~82 ms. Attention is ~66 % of block time at 20k tokens and
   grows quadratically (estimated ~72 % of FLOPs at 720p/81).
4. Custom streamer: mean GPU bubble between blocks 3.4 ms vs 739 ms per block. At this size the weight
   stream is already hidden behind compute; residency can save PCIe traffic (61.9 GB per run) and loader
   CPU time, but a large speed gain at 480p is **not expected** — it has to be measured.
5. `fp8_dequant` showed 2896 BF16 dequant matmuls (209.7 GB of BF16 weight writes) in BF16 runs and
   `calls 0` in the FP8 run. The 0 never proved FP8 GEMMs ran: that counter only existed in the BF16
   path. Fixed (§5).
6. REPORT.md comparison tables were empty because no engine was called `baseline`; runs that differed
   only by `--attention/--fp8-matmul` extras had the same engine label. Fixed (§8).
7. VAE: encode 24.4 s + decode 43.4 s at 480p/49 (93.3 + 152.5 s at full resolution). The default
   256/192 tiling computes 1.66x the frame area at 832x480 and 1.65x at 1280x720 (sliver tiles + 64 px
   overlaps). The I2V pipeline encodes a full-length conditioning video (first frame + zero frames).

## 2. V11 — speed profiles (`--speed-profile`, `tools\wan_profiles.py`)

| Profile | Knobs | Math |
|---|---|---|
| `quality` (DEFAULT) | existing optimized engine, unchanged defaults | exact |
| `balanced` | custom weight streaming, cuDNN SDPA (if compatible), BF16 compute, eager expert release | exact algorithms |
| `turbo-fp8` | balanced + FP8 tensor-core matmul; selecting it is the explicit approximate choice | approximate |
| `auto` | V15 controller picks knobs; bounded by `--quality-pref exact/balanced/fast` | exact unless `fast` |

Explicit flags always win over a profile. A CPU test checks that every pre-V11 option still has its
pre-V11 default. Automatic fallbacks (logged, listed under `fallbacks` in the job JSON):
cuDNN/Sage unavailable at setup or refusing a shape at run time → memory-efficient SDPA (exact);
custom streamer cannot start → diffusers block streaming; FP8 on SM < 8.9 or on a layer that does
not qualify → exact BF16 dequant matmul. `--no-attention-fallback` restores the strict behaviour.

Switching:
- CLI: `tools\wan_video.py --speed-profile balanced ...`, bench presets `quality`, `balanced`, `turbo-fp8`.
- Config: `multimodal\config.json` → `"video": {"speed_profile": "balanced"}` (default `quality`).
- API / Nova monitor: job field `speed_profile`; the monitor's New-job form has a profile selector.
- Hermes: models `wan2.2-i2v-a14b-uncensored-lightx2v-balanced`, `...-turbo-fp8`, `...-auto`
  (re-run `multimodal\Install-Nova-Hermes.cmd` with Hermes closed to copy the updated plugin).

## 3. Expert release fix (`--expert-release`, default `gc`)

- `gc` (new default, behaviour-neutral for the output): one full `gc.collect()` when the low expert's
  first step begins (the moment diffusers drops its last plain reference to the high expert).
- `eager` (balanced/turbo/auto): at the swap, drop every parameter/buffer of the high expert, its
  diffusers hook registries (which hold CPU copies) and the bound-method cycles, so ~15 GB return
  before the low expert pages in, even though the empty module object is still referenced.
- `legacy`: pre-V11.
Expected effect: peak system RAM during the low steps falls by roughly one expert (~14–15 GB).
**ESTIMATE until measured** — the job JSON now records `expert_release[].ram_avail_gain_gb`.

## 4. V12 — adaptive GPU residency (`tools\wan_residency.py`, `wan_stream.py`)

- `--resident-blocks N|auto`, `--residency off|static|adaptive`, `--triple-buffer` (3 slots, prefetch 2).
- Planner: resident blocks only from VRAM left after non-block weights + slots + activation peak
  (x1.3 for allocator fragmentation; or the MEASURED peak from history at the same size) + workspace
  (0.35 GiB) + WDDM reserve (0.5 GiB, other processes/compositor) + safety (0.4 GiB), never above 92 %
  of the governor budget, never fewer than `slots` streamed blocks.
- Adaptive: between steps only, the measured peak reserved memory of the step decides promotion (at most
  4 blocks per step) or demotion (peak above budget, or device free memory below the reserve because
  another process grew). Peak stats are reset when denoising starts so the VAE-encode peak does not
  block residency; the job JSON still reports the overall peak.
- Streamer: resident blocks are copied through the persistent pinned staging buffers (pinned memory
  pool, no per-block pinned allocations); `set_resident()` at safe points; loader time split into
  `staging_copy_ms` (CPU memcpy) and `staging_wait_ms`; per-expert stats in the job JSON.
- RAM: the pinned pool is fixed (2 x 0.356 GiB); whole-expert pinning is not used (it would need a
  second 15 GB copy). Residency is exact (same bytes, different location).
- Planner output tonight (ANALYTIC): 832x480x49 → 2 resident blocks before the first step;
  1280x720x81 → 0 (activations fill the budget). Real gains must be measured.

## 5. V13 — FP8 truth, attention, CUDA (`tools\wan_fp8.py`, `wan_attention.py`)

- Counters (always on, no CUDA sync): `fp8_gemm` = Linear calls that really reached `torch._scaled_mm`
  (counted inside comfy_kitchen's `_fp8_scaled_mm` after it returned), `bf16_dequant`, `bf16_fallback`
  with reasons (`sm<89`, `cpu_device`, `not_fp8_weight`, `layout:*`, `shape_k%16`, `shape_n%16`,
  `empty_input`, `full_precision_flag`, `kitchen_dequant_fallback`), `fp8_share`.
- `--fp8-audit`: profiles one FP8 Linear once and records the CUDA kernel names; an e4m3/fp8 kernel name
  is the evidence that the GEMM ran on FP8 tensor cores. Nothing is inferred from `fp8_matmul=true`.
- LoRA (LightX2V, 406 adapters) stays BF16: merging it into FP8 weights would need requantisation of the
  checkpoint values, which the rules exclude.
- Attention: run-time fallback with per-reason counters; the log now prints the active backend list
  (the old line printed PyTorch's unrestricted choice, "efficient", even in cuDNN mode).
- Chunk size: `--chunk auto-max` also tries 49152/32768/24576 tokens (exact; fewer passes). At 832x480x49
  (20,280 tokens) the default picks 16,384 → 2 query chunks; auto-max allows 1. Default stays `auto`
  so QUALITY is unchanged.
- Researched, not implemented tonight (reasons):
  - Fused QKV with FP8: per-tensor scales differ between q/k/v, comfy_kitchen refuses to concatenate them
    without requantisation.
  - Fused RMSNorm/RoPE (comfy_kitchen has `rms_rope_split_half_`): Wan uses interleaved RoPE in FP64 for
    exactness; a fused FP32 kernel would be an approximate turbo-only option. Candidate for V16.
  - FlashAttention: not compiled into the Windows torch wheel; flash-attn 2 / xFormers not installed
    (no dependency installs without a compatibility check).
  - Sage INT8 (comfy_kitchen): measured only at 17 frames (102.7 s vs cuDNN 104.4 s). Bench preset
    `optimized-custom-sage-fp8` measures it at 49 frames; the auto controller uses it only with
    same-size evidence.
  - BF16 dequant per chunk: 2 chunks per block dequantise each weight twice; `auto-max` halves that at
    480p. Caching the dequantised weight per block is a possible exact V16 item.

## 6. V14 — VAE (`tools\wan_vae.py`)

- `--vae-tiling default|auto|off|HxW[:overlap]`. `auto` = fewest tiles whose ESTIMATED memory fits the
  free budget, 64 px overlap (same as default), even splits with no sliver tiles; on CUDA OOM it steps
  down to smaller tiles and finally to the default tiles. Area computed: default 1.66x (480p) / 1.65x
  (720p); auto can reach 1.0x at 480p (untiled, if the estimate holds) and ~1.2x at 720p. Tile geometry
  changes where seams blend, so `auto` is not bit-identical to `default`: it is in the `auto`/fast path
  and needs the SSIM/visual check.
- `--vae-dtype fp32|bf16|fp16`: FP32 reference path kept as default; reduced precision is opt-in; any
  NaN/Inf in its output triggers an automatic FP32 recompute (recorded under `fallbacks`).
- `--vae-channels-last`: experimental.
- Real progress: hooks on `vae.encoder` / `vae.decoder` count the actual per-tile, per-chunk calls
  (tiles x latent frames) — heartbeat fields `vae_done`, `vae_total`, `vae_eta_s`; the monitor shows
  "VAE 37/315" instead of a bar parked at 100 %.
- Not done: reuse of zero-frame encoder chunks (the conditioning video is mostly zeros, but the causal
  cache carries the first frame forward; bit-exact reuse would need proof that the cache state
  converges). Researched only.

## 7. V15 — auto performance controller (`tools\wan_autotune.py`)

- Inputs: resolution, frames, tokens, steps, budget/free VRAM, available RAM, GPU compute capability,
  working attention kernels, quality preference, MEASURED history.
- Picks: attention backend, weight streaming, slots/prefetch, resident blocks, chunk, VAE tiling, FP8.
- Never scales small-test results to 720p: knobs come from history only at the same token count and
  steps; otherwise the note "unverified at this size" and the preference's default.
- History: every run appends to `outputs\wan\perf-history.jsonl`; `wan_autotune.py ingest <bench dirs>`
  imports bench folders (tonight: the 9 runs of 2026-12-19). `recommend` and `show` are CPU-only.
- Live display (heartbeat → controller → monitor): stage, progress %, elapsed, ETA ± error (from the
  measured steps of this run + VAE decode estimated from this run's encode time, ratio 1.7 ± 15 % from
  the two measured pairs), profile, approximate flag, active optimizations, GPU/RAM/VRAM.
- Time estimates without same-size history are labelled ANALYTIC ±50 %.

## 8. Benchmark

- Presets: `quality`, `balanced`, `turbo-fp8`, `optimized-custom-cudnn`, `optimized-custom-cudnn-fp8`,
  `optimized-custom-sage-fp8`, `optimized-custom-resident`, `optimized-auto`.
- REPORT.md: reference = `baseline`, else `optimized`, else `quality`, else first stable run
  (`--reference` overrides). Columns: total, saved s / %, speedup, denoise tokens·steps/s, frames/s,
  SSIM, video PSNR, latent cos/PSNR, temporal MAD change, peak alloc/reserved VRAM, peak RSS; plus an
  internals table (FP8 GEMMs, fallback reasons, kernel audit, attention fallbacks, streamer H2D,
  expert-release RAM gain, VAE tile plans).
- Cross-folder: `--compare DIR1 DIR2 ...` or `--reference-dir DIR ...` during a run; runs are compared
  only when image, prompt, seed, size, frames and fps match.

**Tomorrow, one command** (≈ 8 min, asks YES first):

```
Nova-Video-Bench-V15.cmd
```

It runs `optimized-custom-cudnn-fp8` and `optimized-auto` at 832x480x49 with detailed profiling and
compares both with yesterday's `optimized` (reference) and yesterday's 202.2 s run.

## 9. Targets (research goals, not guarantees)

720p/81/4 steps: reference 27 min → 18 → 12–15 → 7–10 min. Tonight's changes are not measured.
Attention is the dominant cost at 720p (quadratic in tokens); the measured 480p gains (cuDNN −12 %,
FP8 −23 % total) are not projected to 720p. Case 6 has to be run with the winning profile.

## 10. Files

New: `tools\wan_profiles.py`, `wan_fp8.py`, `wan_residency.py`, `wan_vae.py`, `wan_autotune.py`,
`tools\selftest\test_video_v11_v15.py`, `Nova-Video-Bench-V15.cmd`, this file.
Changed: `tools\wan_video.py`, `wan_stream.py`, `wan_attention.py`, `wan_bench.py`,
`multimodal\common.py`, `controller.py`, `video_guard.py`, `monitor.html`, `workers\video_worker.py`,
`hermes\video_gen\nova-local\__init__.py`. Data: `outputs\wan\perf-history.jsonl` (9 imported runs).

Tests (CPU only): `test_video_v11_v15.py` 24/24 OK; multimodal tests 36/36 OK; `wan_video.py --plan`
(headers only) OK; bench dry run OK. The CUDA mock tests (`tools\selftest\test_video_engine.py`) were not
run tonight (GPU).
