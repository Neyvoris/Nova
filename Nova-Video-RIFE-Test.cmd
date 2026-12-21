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
echo Requires rife-ncnn-vulkan. Double FPS of a constant-rate clip. Allow several minutes.
set "INPUT=outputs\wan\bench\20261220-100641\c8-720x320x17-v19-1-r1.mp4"
if not "%~1"=="" set "INPUT=%~1"
"%NOVA_WAN_PY%" tools\wan_interpolation.py
if errorlevel 1 (
  pause
  exit /b 1
)
set "ANSWER="
set /p "ANSWER=Type YES to start: "
if /I not "%ANSWER%"=="YES" exit /b 1
"%NOVA_WAN_PY%" tools\wan_interpolation.py "%INPUT%" --run
set "RC=%ERRORLEVEL%"
pause
exit /b %RC%

