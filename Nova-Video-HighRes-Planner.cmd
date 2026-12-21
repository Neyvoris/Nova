@echo off
setlocal
cd /d "%~dp0"
set "NOVA_WAN_PY="
for /d %%D in ("%CD%\.omni-cache\environments-v2\wan-video-*") do if exist "%%~fD\Scripts\python.exe" set "NOVA_WAN_PY=%%~fD\Scripts\python.exe"
if not defined NOVA_WAN_PY (
  echo Wan Python environment missing.
  pause
  exit /b 1
)
echo CPU estimates only. Defaults 960x960 81 frames. Use --factor 2 to plan RIFE.
"%NOVA_WAN_PY%" tools\wan_highres.py %*
set "RC=%ERRORLEVEL%"
pause
exit /b %RC%

