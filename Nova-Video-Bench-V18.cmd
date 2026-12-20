@echo off
rem Round V16-V18 check (2026-12-20). Live progress in THIS window while it runs.
rem   QUICK (default): 832x480, 49 frames, LightX2V 4 steps, engine optimized-v18 (= Auto Fast with the V16-V18
rem                    engine: memory-aware VAE tiles, V17.1 residency, GPU frame conversion, memory manager).
rem                    Compared with the SAVED V15 Auto Fast run of 2026-12-20 00:23 (173.9 s, outputs\wan\bench\
rem                    20261220-001951): identical image, prompt, seed, size, frames, fps, scheduler. That run is a
rem                    historical baseline: it is not re-run. About 4-5 minutes.
rem   QUICK + CONTROL: also runs optimized-v18-control (same engine with the V17/V18 changes off) in the same
rem                    session, so today's machine state is compared too. About 8-10 minutes.
rem   FULL:            1280x720, 81 frames (case 6). Only when chosen explicitly. About 20-30 minutes.
rem This LOADS Wan 2.2 A14B on the GPU. Close GPU-heavy programs first (games, video in browsers, other AI tools).
setlocal
chcp 65001 >nul
cd /d "%~dp0"
echo NOVA VIDEO ENGINE V18 benchmark
echo.
echo   1 = QUICK   832x480x49, optimized-v18 vs saved V15 Auto Fast (historical baseline)   ~5 min
echo   2 = QUICK + CONTROL   adds optimized-v18-control in this session                     ~10 min
echo   3 = FULL    1280x720x81, optimized-v18                                               ~20-30 min
echo.
set "MODE="
set /p "MODE=Choose 1, 2 or 3 (Enter = 1, Q = quit): "
if /I "%MODE%"=="Q" exit /b 0
if "%MODE%"=="" set "MODE=1"
if "%MODE%"=="1" call Nova-Video-Benchmark.cmd --run --cases 3 --engines optimized-v18 --profile detailed --reference optimized-auto --reference-dir outputs\wan\bench\20261220-001951
if "%MODE%"=="2" call Nova-Video-Benchmark.cmd --run --cases 3 --engines optimized-v18,optimized-v18-control --profile detailed --reference optimized-auto --reference-dir outputs\wan\bench\20261220-001951
if "%MODE%"=="3" call Nova-Video-Benchmark.cmd --run --cases 6 --engines optimized-v18 --profile light
