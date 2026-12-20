@echo off
rem Round V19.1 benchmark (2026-12-20): ONE generation, 720x320, 49 frames, 16 FPS, LightX2V 4 steps,
rem speed profile v19.1 (custom streaming 0 resident / 2 slots, cuDNN attention, FP8 matmul = APPROXIMATE,
rem measured VAE tiles in FP32, hard VRAM cap at the physically free VRAM, conditioning cache), detailed profiling
rem (CUDA events per block: GPU compute, attention and GPU wait times; one sync per step).
rem Live progress in THIS window. Results: outputs\wan\bench\<time>\REPORT.md (stage breakdown table).
rem This LOADS Wan 2.2 A14B on the GPU. Close GPU-heavy programs first (games, video in browsers, other AI tools).
setlocal
chcp 65001 >nul
cd /d "%~dp0"
echo NOVA VIDEO ENGINE V19.1 benchmark: 720x320, 49 frames, 16 FPS, 4 steps, profile v19.1
echo Target 60-90 s is a TARGET, not a promise. About 2-3 minutes.
echo.
call Nova-Video-Benchmark.cmd --run --cases 7 --engines v19-1 --fps 16 --profile detailed
