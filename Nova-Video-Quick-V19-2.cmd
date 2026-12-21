@echo off
setlocal
cd /d "%~dp0"
echo 720x320 17 frames, 16 fps, Wan FP8, v19.2-native. Allow 1-3 min per run.
call Nova-Video-Benchmark.cmd --run --cases 8 --engines v19.2-native --fps 16 --profile light
