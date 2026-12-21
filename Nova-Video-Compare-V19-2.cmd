@echo off
setlocal
cd /d "%~dp0"
echo 720x320 49 frames, 16 fps, Wan FP8, v19-1,v19.2-native. Allow several minutes per run.
call Nova-Video-Benchmark.cmd --run --cases 7 --engines v19-1,v19.2-native --fps 16 --profile detailed --reference v19-1 --fp8-audit --cond-cache off --embed-cache off
