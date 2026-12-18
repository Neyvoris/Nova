@echo off
rem Nova video engine diagnostics. Loads NO model: versions, checkpoint sizes, GPU state,
rem attention kernels (tiny test tensors), VRAM plan of the benchmark sizes, controller state,
rem GPU driver events from the Windows System log (read-only). Extra args go to tools\wan_diag.py.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
call "%~dp0tools\nova-env.cmd"
if not defined UV_CACHE_DIR set "UV_CACHE_DIR=%CD%\.omni-cache"
uv run --no-project --python 3.12 --script tools\wan_diag.py --json outputs\wan-diagnostics.json %*
if errorlevel 1 goto failed
echo.
echo Model-free checks of the checkpoints and schedule:
uv run --no-project --python 3.12 --script tools\wan_video.py --plan
pause
exit /b 0
:failed
echo Stopped. See the message above.
pause
exit /b 1
