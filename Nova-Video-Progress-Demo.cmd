@echo off
rem Round V16 progress DEMO: about 18 seconds, NO model is loaded and NOTHING runs on the GPU.
rem Two simulated video jobs go through the real telemetry and the real live dashboard of this window.
rem Open Nova Monitor (http://127.0.0.1:8765) at the same time: its "Video generation" section shows the same
rem jobs, marked DEMO. Demo files go to outputs\wan\demo (never into benchmark results or history).
rem   Nova-Video-Progress-Demo.cmd --fail      the second job fails on purpose (error display)
rem   Nova-Video-Progress-Demo.cmd --speed 0.5 slower (about 36 s)
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not defined UV_CACHE_DIR set "UV_CACHE_DIR=%CD%\.omni-cache"
uv run --no-project --python 3.12 tools\wan_demo.py %*
echo.
echo Demo finished. Press any key to close this window.
pause >nul
