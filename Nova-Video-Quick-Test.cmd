@echo off
rem Round V19.1 quick test (2026-12-20): 720x320, 17 frames, 16 FPS, LightX2V 4 steps, profile v19.1, light
rem telemetry. Checks that the engine starts, generates and saves a video; not a performance measurement.
rem This LOADS Wan 2.2 A14B on the GPU. About 1-2 minutes.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
echo NOVA VIDEO ENGINE quick test: 720x320, 17 frames, 4 steps, profile v19.1
echo.
call Nova-Video-Benchmark.cmd --run --cases 8 --engines v19-1 --fps 16 --profile light
