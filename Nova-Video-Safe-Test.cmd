@echo off
rem Nova video engine safe test. Runs ONLY tiny mock-tensor tests (random weights, a few MB on the GPU):
rem   1. tools\selftest\test_video_engine.py  - VRAM plan, attention modes, chunked blocks, weight streamer, streamed T5
rem   2. tools\wan_selftest.py               - whole pipeline on a tiny random Wan, baseline vs optimized latents
rem   3. multimodal model-free tests          - controller, recovery, stall detection, retry rules
rem No Wan, T5, VAE or Qwen model is loaded. Close Nova text/video jobs first anyway.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
call "%~dp0tools\nova-env.cmd"
if not defined UV_CACHE_DIR set "UV_CACHE_DIR=%CD%\.omni-cache"
echo [1/3] Engine module tests
uv run --no-project --python 3.12 --script tools\selftest\test_video_engine.py
if errorlevel 1 goto failed
echo.
echo [2/3] Tiny-model pipeline self-test
uv run --no-project --python 3.12 --script tools\wan_selftest.py
if errorlevel 1 goto failed
echo.
echo [3/3] Multimodal controller tests (no models)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\nova-multimodal.ps1" diag -Tests
if errorlevel 1 goto failed
echo.
echo All safe tests passed. No real model was loaded.
pause
exit /b 0
:failed
echo A test failed. See the output above.
pause
exit /b 1
