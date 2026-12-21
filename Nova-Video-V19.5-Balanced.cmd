@echo off
rem Nova Video Engine V19.5 Balanced. 960x960, 129 frames, 16 fps: INT8 self-attention, exact cross-attention, 65 generated frames + RIFE 2x.
rem Drop a picture on this file to use it; without one the default test picture is used. Asks for YES before the GPU starts.
rem Extra engine flags after --, for example:  "%~nx0" photo.png -- --interpolate 1
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "NOVA_WAN_PY="
for /d %%D in ("%CD%\.omni-cache\environments-v2\wan-video-*") do if exist "%%~fD\Scripts\python.exe" set "NOVA_WAN_PY=%%~fD\Scripts\python.exe"
if not defined NOVA_WAN_PY (
  echo Wan Python environment missing. Run Nova-Video-Benchmark.cmd once to create it.
  pause
  exit /b 1
)
"%NOVA_WAN_PY%" tools\wan_v195_launch.py balanced %*
echo.
pause
