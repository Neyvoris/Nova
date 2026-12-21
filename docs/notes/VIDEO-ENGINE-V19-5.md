# Nova Video Engine V19.5: quality recovery (2026-12-21)

Wan 2.2 I2V A14B, LightX2V 4 steps, RTX 4060 8 GB. Everything under "Measured" comes from runs on this PC with the
same picture, prompt and seed (one seed, one picture). Estimates are in their own section.

## Root cause
1. **Temporal sparse attention (V19.2 sparse/turbo, V19.3 balanced) is the cause of the transformations.** Each group of
   three latent frames sees a different set of key frames. At a group boundary the person and the lettering are replaced
   in a single generated step (960x960: output frame 80 to 84; 480x480 with sparse as the ONLY change: frame 20 to 21;
   both are the start of latent frame 6).
2. **INT8 on cross-attention adds numerical drift.** V19.3 used the INT8 kernel for text cross-attention too. On real
   activations its error there is 6 to 14 % on average and up to 56 % (block 0, step 4). In self-attention it is about
   1 % in every layer and step, so there are no "sensitive layers" to protect in self-attention.
3. **FP8 matmul** changes the result more than INT8 self-attention does, but by eye the action, face and board are the same.
4. **RIFE** does not change identity. It smears fast hands, at 4x and also at 2x.
5. **MP4 export** used x264 CRF 25, which softens fine texture. V19.5 uses CRF 17.
6. **Memory:** in the 65-frame V19.4 run reserved VRAM grew 4.06 to 6.39 GiB while the peak need was 4.12; two of four
   steps spilled or ran out of RAM and took 626 s and 1373 s instead of about 230 s.

Checked and not the cause: Wan I2V conditioning (first frame, mask, VAE normalisation match the diffusers pipeline),
text padding, custom weight streaming (bit-identical), LoRA coverage (406 of 406 layers) and strength, expert split 2+2,
CFG 1. The negative prompt has no effect at CFG 1. The LightX2V training timesteps (`--sigma-schedule distill`) gave no
visible gain in one 480x480 test, so the checkpoint author's schedule stays the default. Step count and guidance unchanged.

Not solved by the engine: hair turning into a ponytail when the head turns, and the camera moving at 33/65 frames. The
exact reference shows them too. The test picture is only 512x512.

## Measured: 480x480x33, all frames generated, one change at a time
| Run | Total s | SSIM to reference | PSNR dB | Latent cosine |
|---|---:|---:|---:|---:|
| reference (BF16, cuDNN, dense) | 77.1 | | | |
| memory-efficient kernel instead of cuDNN (both exact) | 80.6 | 0.813 | 23.7 | 0.984 |
| INT8 self-attention, exact cross (hybrid) | 70.6 | **0.858** | 25.8 | 0.990 |
| INT8 self and cross (V19.3 style) | 70.2 | 0.655 | 19.6 | 0.948 |
| FP8 matmul | 65.6 | 0.646 | 20.2 | 0.959 |
| INT8 self and cross + FP8 | 60.9 | 0.684 | 20.9 | 0.962 |
| hybrid + FP8 | 60.7 | 0.631 | 18.9 | 0.938 |
| distill timesteps | 74.9 | 0.583 | 19.1 | 0.938 |
| **temporal sparse 50 %** | 80.6 | **0.372** | 13.6 | 0.698 |

Two exact kernels already differ by SSIM 0.813, because rounding grows over four steps. Hybrid is inside that noise.
With FP8 on, hybrid was not better than INT8 everywhere. At this small size sparse was not even faster.
The same settings run twice give bit-identical latents.

## Measured: 480x480x129 frame study
| Run | Generated | Total s | s/step | RIFE SSIM, hidden real frames at twice the spacing |
|---|---:|---:|---:|---:|
| every frame generated | 129 | 323.0 | ~55 | 0.938 |
| exact + RIFE 2x | 65 | 158.5 | ~23 | 0.902 |
| Balanced preset + RIFE 2x | 65 | 128.0 | ~20 | 0.903 |
| Fast preset + RIFE 4x | 33 | 73.0 | ~9 | 0.900 |

Balanced ran after the exact 65-frame run and reused its cached VAE encoding (14 s of the difference). By eye: 129
generated frames keep the camera, the framing and the hands best. 65 + 2x blurs quick hand waves and the camera moves in.
33 + 4x is slower motion with ghosting at the start of the wave. Mean frame difference to the 129-frame run is meaningless,
because a different frame count produces a different performance.

## What changed
- `--attention hybrid`: INT8 self-attention, exact cross-attention; `--dense-layers`, `--dense-steps`, `--cross-attention`;
  `--attention-audit` records the INT8 error per layer and step. Modes: reference/efficient/cudnn (dense), sage, hybrid.
- `--denoise-guard on`: per-step allocator limit, cache returned between steps, a step that runs out of VRAM is repeated
  with half the chunk, expert file pages handed back below 1.5 GB free RAM. Resolution, frames, steps and precision never
  change. Tested with two forced OOMs (480x480x33): the run finished; relative latent difference 0.093 from the other
  chunk size's rounding, compared with about 0.18 between two exact kernels.
- `--chunk auto-safe`, `--image-fit aspect|crop|pad` (EXIF rotation, transparency on white, aspect keeps the whole
  picture), `--video-crf`, `--save-native on`, `--sigma-schedule`. NaN/Inf check after every step.
- RIFE 4x uses batched passes. `tools/wan_quality_report.py` writes QUALITY.md and contact sheets.
- Defaults outside the V19.5 presets are unchanged; V19.1 to V19.4 presets behave as before.

## Presets
| | Attention | Matmul | Generated for 129 | Notes |
|---|---|---|---|---|
| v19.5-quality | exact cuDNN | BF16 | 65 + RIFE 2x | `--interpolate 1` generates all frames |
| v19.5-balanced | hybrid | BF16 | 65 + RIFE 2x | |
| v19.5-fast | INT8 | FP8 | 33 + RIFE 4x | REDUCED QUALITY; `--temporal sparse` only by hand |

Start: `Nova-Video-V19.5-Quality.cmd`, `-Balanced.cmd`, `-Fast.cmd`, `-Compare.cmd` (menu). Drop a picture on them to use
it. Each asks for YES.

## Estimates, NOT measured
- No V19.5 run at 960x960 has been made. From kernel timings and V19.4 clean steps: Quality about 160 to 200 s per step,
  15 to 20 min in total; Balanced faster.
- 129 generated frames at 960x960 need about 5.0 to 5.3 GiB and do not fit while other programs hold 3 GB of VRAM.
  720x720x129 has about the same token count as 960x960 with 65 frames (Compare menu 4).
- Whether the memory guard removes the 626/1373 s steps is only shown by the 960x960 run.

## Rollback
Copy the files of `backup-video-v19-4-pre-v19-5-2026-12-21` back, or select an older profile (`--speed-profile v19.4-control`).
