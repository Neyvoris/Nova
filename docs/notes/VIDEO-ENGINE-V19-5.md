# Nova Video Engine V19.5: quality recovery (2026-12-21)

Wan 2.2 I2V A14B, LightX2V 4 steps, RTX 4060 8 GB. Everything under "Measured" comes from runs on this PC with the
same picture, prompt and seed (one seed, one picture). Estimates are in their own section.

## Second pass (2026-12-24)
An independent check of the work below, on the same PC, and the first full 960x960 video (Balanced, 655 s).

**Confirmed.** Sparse attention changes the subject. A second picture (a robot, 480x480x33) behaves the same way: SSIM to
the reference 0.830 with sparse, 0.980 with hybrid. In the earlier 960x960 runs the person and the lettering change by
frame 96 with sparse and not with dense attention. VAE tile seams are not a cause (decode RMS difference to untiled 0.004
to 0.007 on a signal of 0.55, 480x480).

**Fixed 1: latents were rounded to BF16 after every step.** The diffusers Euler scheduler casts the latents to the model's
output type, which leaves 8 significant bits. `--latent-precision fp32` keeps them exact (V19.5 presets). SSIM between the
two is 0.921 at 480x480x33. That is less than the gap between two exact kernels (0.813), so this is a correctness fix, not
a proven visible improvement.

**Fixed 2: the same seed could give a different video.** The tiles used to encode the input picture followed free VRAM.
2 instead of 3 tiles gave SSIM 0.796 with everything else equal. Proof: forcing the 3 tiles of 21 December reproduces that
run's latents bit for bit. `--cond-encode fixed` makes the tiles depend on the video size only (V19.5 presets); two runs
with VRAM limits of 7.0 and 4.4 GiB gave bit-identical latents. Limits: the final VAE decode and, at 129 generated frames,
the chunk size still follow free VRAM. Cost: encoding a new 960x960x65 picture took 85 s (V19.4 log: about 58 s); the
result is cached for the next run with the same picture and size.

**Fixed 3: Balanced with 129 generated frames at 960x960 ran out of VRAM in every INT8 call** and fell back to the slowest
exact kernel. INT8 needs 2.84 GiB extra there, cuDNN 1.13. Hybrid now switches to cuDNN after the first failure and logs
it. Old and new code alternated, two runs each: 18.3 to 19.0 s per block before, 13.2 to 13.3 s after. The normal
65-frame Balanced preset was not affected. At 129 frames Balanced is therefore no faster than Quality.

**Tried, not adopted** (one picture, one seed): the checkpoint author's sampler for the low-noise stage (`--low-sampler
sde`; SSIM 0.836 to the reference, by eye no better), and describing the hair in the prompt (the ponytail still appears).

### Measured at 960x960, 129 output frames: transformer blocks only (`tools/wan_fit_probe.py`)
| Preset | Generated | Peak GiB | Reserved GiB | s per block | One step (40 blocks) | 4 steps |
|---|---:|---:|---:|---:|---:|---:|
| Quality | 65 | 3.85 | 4.17 | 4.3 to 5.6 | 172 to 223 s | 11 to 15 min |
| Balanced | 65 | 3.86 | 4.39 | 2.8 to 3.6 | 111 to 144 s | 7 to 10 min |
| Fast | 33 | 2.97 | 3.39 | 0.9 to 1.2 | 38 to 48 s | 3 min |
| Quality, `--interpolate 1` | 129 | 5.37 | 5.89 | 13.1 to 16.8 | 524 to 672 s | 35 to 45 min |

Memory and seconds per block are measured; step and 4-step times are 40 x and 160 x the block time. Model loading, VAE and
RIFE are not included. The ranges are two sessions on the same day; the PC was about 25 % slower in the first one and the
reason is unknown. Other programs held under 1 GB of VRAM. Shared memory was 1.08 GiB in every setup, whatever the size.

### First full 960x960 video: Balanced (measured 2026-12-24 18:08)
960x960, 129 frames at 16 fps, 65 generated + RIFE 2x, default test picture and prompt, one run.

| Part | Time |
|---|---:|
| Total | **655.3 s** (10 min 55 s) |
| 4 steps | 111.3 / 112.0 / 111.1 / 112.0 s |
| Encoding the picture (15 fixed tiles; cached for the next run) | 84.4 s |
| VAE decode (8 tiles) | 95.0 s |
| RIFE and MP4 | 15.8 s |

Reserved VRAM peaked at 4.52 GiB during the steps and 6.02 GiB in the whole run. No out-of-memory retry, no attention
fallback, no lowered setting. The guard handed expert file pages back once; the PC started with 16.0 GB of free RAM and
RAM use was 28.7 of 31.8 GB in step 4. The step time matches the block probe (110.7 s). For comparison, the V19.4 restore
run (exact attention, same size and frame count) took 2733 s with steps of 234, 626, 229 and 1373 s. Attention and memory
handling both changed since then, so the difference is not the effect of one fix.

By eye: the same person, glasses, shirt and lettering in the whole video, no swap at the old break point (frame 80 to 84),
hands mostly clean. The hair becomes a bun from frame 102, when the head turns. The camera moves in and back. One picture,
one seed. Quality, Fast and NATIVE have not been run at this size.

**Motion speed.** 65 generated frames stretched to 129 show about 4 s of motion over 8 s, so movement is at half speed;
33 frames show about 2 s. Only 129 generated frames play at normal speed. The launchers say this now, and Quality offers
it: type NATIVE instead of YES. This follows from the frame counts.

Tools: `tools/wan_fit_probe.py` (Compare menu 6, a few blocks, no video), Compare menu 5 (latent precision and sampler).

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
- Only Balanced has been run as a full 960x960 video. For Quality, Fast and NATIVE, block timings and memory are measured
  (second pass above); their total time and picture quality at that size are not.
- 129 generated frames at 960x960 reserve 5.89 GiB, so they will not fit while other programs hold about 2 GB or more.
  720x720x129 has about the same token count as 960x960 with 65 frames (Compare menu 4).
- Whether the memory guard removes the 626/1373 s steps is only shown by the 960x960 run.

## Rollback
Second pass only: copy the files of `backup-video-v19-5-pre-second-pass-2026-12-24` back, or add
`--latent-precision bf16 --cond-encode vram`. Copy the files of `backup-video-v19-4-pre-v19-5-2026-12-21` back, or select an older profile (`--speed-profile v19.4-control`).
