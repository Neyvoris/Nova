@echo off
setlocal
cd /d "%~dp0"
echo 960x960 81 frames, 16 fps, Wan FP8, v19.2-highres. Long GPU job. Budget 30+ min. Actual time unknown.
call Nova-Video-Benchmark.cmd --run --cases 9 --engines v19.2-highres --fps 16 --profile detailed
