@echo off
rem Round V19.1 A/B (2026-12-20): identical image, prompt, seed, 720x320, 49 frames, 16 FPS, 4 steps.
rem   1. v18-1-compat   V18.1 behaviour pinned (Auto Fast, "auto" VAE tiles, no physical cap, stock FP8 scale,
rem                     no conditioning cache, 0 resident blocks / 2 slots)      = REFERENCE
rem   2. v19-1-nocache  V19.1 with the conditioning cache off (fair cold comparison: same work as 1)
rem   3. v19-1          V19.1 as shipped (conditioning cache on: a hit only if this image/size was encoded before)
rem REPORT.md: total time, stage breakdown, speedup, SSIM / PSNR / latent cosine against run 1.
rem Same FP8 math in all three (approximate in all three), so quality differences come from the V19.1 changes.
rem This LOADS Wan 2.2 A14B on the GPU three times (one process each). About 6-9 minutes.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
echo NOVA VIDEO ENGINE V19.1 compare: V18.1-compatible vs V19.1 at 720x320x49, 4 steps
echo.
call Nova-Video-Benchmark.cmd --run --cases 7 --engines v18-1-compat,v19-1-nocache,v19-1 --fps 16 --profile detailed --reference v18-1-compat
