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
echo Extract a trusted rife-ncnn-vulkan Windows release to tools\rife or set NOVA_RIFE_DIR.
echo Set NOVA_RIFE_MODEL to the bundled model directory name. Default rife-v4.6.
echo No automatic installation. Checking files only.
echo Windows releases: https://github.com/nihui/rife-ncnn-vulkan/releases
if not "%~1"=="" set "NOVA_RIFE_DIR=%~1"
"%NOVA_WAN_PY%" tools\wan_interpolation.py
set "RC=%ERRORLEVEL%"
pause
exit /b %RC%

