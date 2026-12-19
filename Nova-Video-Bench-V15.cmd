@echo off
rem Round V11-V15 check (2026-12-19): one short real benchmark, 832x480, 49 frames, LightX2V 4 steps.
rem   A = optimized-custom-cudnn-fp8  (yesterday's fastest config, 202.2 s, now with FP8 counters + kernel audit)
rem   B = optimized-auto              (V15 controller, quality-pref fast: + adaptive residency, eager expert
rem                                    release, larger exact chunks, VAE auto tiling)
rem Both are compared with yesterday's exact 'optimized' run (reference) and with yesterday's A run, because the
rem inputs (image, prompt, seed, size, frames, fps) are identical. REPORT.md lands in the new bench folder.
rem This LOADS Wan 2.2 A14B on the GPU (about 8 minutes). It asks for YES first.
cd /d "%~dp0"
call Nova-Video-Benchmark.cmd --run --cases 3 --engines optimized-custom-cudnn-fp8,optimized-auto --profile detailed --reference-dir outputs\wan\bench\20261219-225158 outputs\wan\bench\20261219-231306
