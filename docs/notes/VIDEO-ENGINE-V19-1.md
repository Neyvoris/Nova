# Nova video engine V19.1 — unified performance release (2026-12-20)

Wan 2.2 I2V A14B FP8, LightX2V 4 steps, RTX 4060 8 GB (PCIe 4.0 x8), i7-12700KF, Windows 11.
Primary target: 720x320, 49 frames, 16 FPS, 4 steps; goal 60–90 s (a target, not a promise).

**Status: code done, CPU-only tests pass. Nothing here was run on the GPU.** No Wan model was loaded, no video
was generated, no GPU benchmark was started. Every number marked MEASURED comes from Mark's runs of 2026-12-19/20;
everything else is marked ESTIMATE. Backup of the V18.1 sources: `backup-video-v18-1-pre-v19-1-2026-12-20\`.
The Qwen text engine was not touched. Model weights and checkpoints were not touched.

Note on hardware: the request said 24 GB of system RAM; every log of this machine reports 31.8 GB total
(17–18 GB available at start with the usual apps open). The memory logic uses the measured values, not either
number.

## What the measurements showed (inputs to V19.1)

| Finding | Evidence (MEASURED) | Consequence |
|---|---|---|
| Large VAE tiles are slow because of memory, not geometry | decode bench 2026-12-20 02:21 (832x480x49, no cap, ~1.8 GiB VRAM held by other apps): 384² 32.6 s / reserved 4.91 GiB; 416² 39.2 s / 5.73; 448² 48.1 s / 6.71; 480² 114.7 s / 7.97. 384/416/448 compute the same area (6 tiles), yet time rises with reserved memory. In the V15 run (capped, nothing else on the GPU) the same 480² geometry decoded in 27.3 s | The slowdown is WDDM paging into shared memory once reserved memory passes physically free VRAM. The tile choice must fit the *reserved* peak into *physically free* VRAM |
| V18 decode spilled | V18 run 20261220-020631: decode 480x480/2 tiles 86–90 s, budget 5.42 GiB, physical 6.19, est. allocated 5.37 → reserved ≈ 6.3 | same cause |
| Governor cap above physical VRAM | `cudaMemGetInfo` said 6.94 GiB free while other apps held 1.8 GiB; cap 6.44 GiB; denoise 3.42 GiB allocated but 5.99 reserved; 1.83 GiB shared during step 1; total 268.5 s vs 173.9 s for the same knobs on a clean GPU | cap at physical VRAM so the allocator reuses its cache instead of growing into shared memory |
| Residency promotion causes OOM | run 20261220-014702: 0 → 6 resident blocks, OOM at step 4 (requested 398 MiB, 1.02 GiB reserved-unused) | kept: 0 resident, 2 slots (V18.1). Not changed |
| Weight streaming is hidden behind compute | GPU bubble 0–3 ms per ~740 ms block; per-block syncs only at safe points (set_resident, close) | no streamer rewrite: double buffering + events already work; triple buffering not justified |
| FP8 activation scale costs an extra activation copy | comfy_kitchen `torch.amax(tensor.abs())` materialises `abs()` (FFN input at 832x480x49 ≈ 560 MB BF16) per Linear; no host sync (no `.item()`) | single-pass `aminmax`, bit-identical |
| VAE conditioning encode repeats | 16.8–18.3 s at 832x480x49 for the same image | persistent conditioning-latent cache |
| Expert switch | swap 5.7–8.6 s: release 0.4–2.5 s, low read 0.8–1.1 s, LoRA attach 2.6–4.6 s, hooks 0.2–0.4 s | async next-expert *loading* rejected (needs ~14.6 GB more RAM; only 17 GB available at start). Guarded file-cache prefetch added as EXPERIMENTAL, off |
| Process start | `INITIALIZING` 13.9 s (Python/torch/diffusers import, CUDA init) before any model work | not addressed in V19.1 (V20: persistent worker) |
| Source image preprocessing | image_preprocess 0.04 s, image_to_tensor 0.014 s | not worth caching (hashing costs as much) |
| Attention | 832x480x49 BF16: cuDNN 229.8 s vs efficient 247.6 s; Sage INT8 444.2 s (FP8 run) — slower and approximate | cuDNN stays; Sage rejected; Flash not measured on this GPU yet |
| FP8 matmul | 832x480x49: cuDNN+FP8 201.8–202.2 s vs cuDNN BF16 229.8 s (−12 %); SSIM 0.967 vs exact | kept in v19.1 (approximate, labelled); v19.1-exact without it |

## Implemented

1. **Speed profiles `v19.1` and `v19.1-exact`** (`tools/wan_profiles.py`). v19.1: custom streamer with 0 resident
   blocks and 2 slots, residency off, cuDNN SDPA, FP8 matmul with the single-pass scale (APPROXIMATE — selecting
   the profile is the explicit choice), eager expert release, chunk auto-max, VAE FP32 with `measured` tiles,
   memory-aware VAE, physical VRAM cap, conditioning cache, GPU frame conversion. v19.1-exact: same, BF16.
   Aliases `v19`, `v19-1`. Existing profiles unchanged; explicit flags still win. Controller accepts both names.
2. **Resolution-aware VAE tiles** (`tools/wan_vae.py`, mode `measured`; `full` = also allow one full-frame tile,
   EXPERIMENTAL). Picks the fewest computed pixels whose *reserved* peak (measured bytes/px × measured
   reserved/allocated 1.17, weights included) fits the budget that `wan_memory.vae_budget` derives from physically
   free VRAM. Even splits only. 720x320 → 2 tiles of 320x424 (area factor 1.089; est. reserved 3.85 GiB). The old
   `auto` would pick 480x480 at 832x480 with a 5.42 GiB budget; `measured` picks 304x480. OOM fallback steps down
   within `measured`, then to the default 256 px tiles. FP32 stays the default; BF16/FP16 stay optional.
   Named rectangles (`384x448`, `320x384`, …) keep working. Tile timings now go into the history and the auto
   controller uses a measured-fastest geometry once at least two geometries were measured at that frame size.
3. **Attention / FP8** (`tools/wan_fp8.py`): `--fp8-amax fast` patches comfy_kitchen's dynamic activation scale
   to `max(|min|, |max|)` from one `aminmax` (bit-identical scale → bit-identical FP8 activations; unit-tested
   against the stock expression for BF16/FP16/FP32). Static checkpoint scales untouched; any error falls back to
   the stock call. Attention: kept cuDNN (measured fastest exact); Sage stays approximate and slower; Flash
   remains selectable (`--attention flash`) for a measurement.
4. **Weight streamer**: inspected, no change. Syncs only at safe points; GPU bubble measured 0–3 ms. The report
   now shows weight transfer (GiB, host seconds), GPU compute, attention and GPU wait time (CUDA events, detailed
   profiling).
5. **Memory** (`tools/wan_vram.py`, `wan_video.py`): `--physical-cap on` lowers the hard cap to physically free
   VRAM (nvidia-smi total − other processes − 0.25 GiB) before planning; never raised; below a 3.5 GiB floor the
   cap is kept and a warning is logged (a lower cap would be a certain OOM). GPU cleanup (`gc` + `empty_cache`)
   after every job, success or failure. V18.1 protections kept (0 resident, guarded residency, memory guard).
6. **Conditioning-latent cache** (`tools/wan_condcache.py`, `--cond-cache on`): key = blake2b of the exact tensor
   passed to `vae.encode` (covers image content, resolution, frame count, resize/crop) + VAE file identity +
   VAE dtype + tile geometry + diffusers version + format. Stores the DiagonalGaussian parameters (~6 MB at
   720x320x49), LRU-bounded (32 entries, 2 GiB), atomic writes, digest check on read (corrupt → deleted, miss).
   Only stored when the first tile plan succeeded without OOM fallback or FP32 retry, so hits are bit-identical.
   Hits/misses/seconds saved in the job meta, the dashboard and REPORT.md. Prompt embedding cache unchanged
   (already persistent); its hit/miss now shows in the dashboard and report.
7. **Expert switch**: async preparation of the next expert rejected (RAM). EXPERIMENTAL `--expert-prefetch on`
   (`tools/wan_prefetch.py`): reads the low expert file into the OS cache during the high steps only when
   available RAM ≥ file size + 6 GB, stops under pressure or at the swap; never two experts as torch objects.
   With 17 GB available it does not start (logged).
8. **Autotune history** (`tools/wan_autotune.py`): every record carries VAE tile timings, shared peak, cap and cache
   state. Records are rejected for CUDA OOM, failure, shared spill > 1.0 GiB, or regression (> 1.25× the best run
   of the same size *and the same knobs*). A configuration key is excluded only when none of its runs was clean
   (the same knobs ran 173.9 s clean and 268.5 s with other apps on the GPU). The auto controller now uses
   `measured` VAE tiles instead of `auto`. History lines get `"rejected": "<reason>"`.
9. **Dashboard** (`tools/wan_console.py`, `wan_telemetry.py`): new lines Active (optimizations) and Weights
   (transfer GiB / seconds, GPU compute and wait with detailed profiling, else cache text/cond). Existing stage,
   step, block, tile, GPU/VRAM/shared/RAM, elapsed, remaining, ETA, warnings unchanged.
10. **Launchers**: `Nova-Video-Bench-V19-1.cmd` (case 7 = 720x320x49, v19.1, detailed), `Nova-Video-Compare-V19-1.cmd`
    (v18-1-compat reference, v19-1-nocache, v19-1; same image/prompt/seed/size/frames/fps), `Nova-Video-Quick-Test.cmd`
    (case 8 = 720x320x17). All go through `Nova-Video-Benchmark.cmd`, which asks for YES before loading the model.
11. **Report**: new "Stage breakdown" table (total, init, prompt, model load, VAE encode, high, switch, low,
    per step, VAE decode, save, weights, GPU compute, attention, GPU wait, cache text/cond, peak shared), plus the
    existing speedup and SSIM/PSNR/latent-cosine comparison and peaks.

## New CLI flags (wan_video.py; defaults keep earlier behaviour)

`--physical-cap on|off` (off) · `--fp8-amax fast|stock` (stock) · `--cond-cache on|off` (off) ·
`--cond-cache-size N` (32) · `--expert-prefetch off|on` (off) · `--vae-tiling measured|full` (new modes).
Bench presets: `v18-1-compat`, `v19-1`, `v19-1-exact`, `v19-1-nocache`; cases 7 (720x320x49), 8 (720x320x17).

## Tests (CPU only, `CUDA_VISIBLE_DEVICES=` empty)

- `tools/selftest/test_video_v19_1.py` 23/23 (profiles, tile planner, OOM fallback, FP8 scale bit-identity,
  cache roundtrip/corruption/bounds, prefetch decision, autotune rejection, bench presets, console, governor).
- `test_video_v16_v18` 6/6, `test_video_v11_v15` 24/24, `test_wan_stream_cleanup` 2/2,
  `multimodal/tests/test_video_guard` 9/9; `py_compile` of all `tools/wan_*.py` and the controller.
- Dry runs: `wan_video.py --plan --speed-profile v19.1` (720x320x49), `wan_bench.py --cases 7,8` (plan only),
  `wan_demo.py`. `tools/selftest/test_video_engine.py` needs the GPU and was not run.

## Expected effect at 720x320x49 (ESTIMATE, not measured)

Scaled from the 832x480x49 measurements by token count (11 700 vs 20 280): steps ≈ 4 × 14–16 s; VAE decode with
2 tiles ≈ 12–18 s; encode ≈ 8–10 s (≈ 0 s on a cache hit); load + switch ≈ 12 s; process start ≈ 14 s.
Total ≈ 100–120 s cold, ≈ 90–110 s with a conditioning-cache hit. The 60–90 s target is likely NOT reached
without V20 work (persistent worker, faster switch). The largest V19.1 gain is expected when other apps hold
VRAM (no spill, small tiles): the V18 run lost ~95 s that way. Mark's benchmark decides.

## Remaining bottlenecks (V20 candidates)

1. Process start 14 s + expert load 4–6 s per job → persistent worker keeping CUDA, VAE and the text cache warm.
2. Expert switch 6–9 s, mostly LoRA attach (2.6–4.6 s per expert) → pre-merged LoRA weights stored once.
3. First step of each expert 3–9 s slower (lazy mmap page-ins) → sequential read-ahead when RAM allows.
4. Allocator cache/fragmentation (3.4 GiB allocated vs 6.0 GiB reserved) → smaller chunk at 720x320 or
   expandable segments, measured A/B.
5. Flash SDPA and FP8 attention not measured on this GPU.
6. VAE decode is still 20–40 % of the total at 480p.
