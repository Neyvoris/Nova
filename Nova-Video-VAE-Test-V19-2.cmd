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
echo GPU VAE decode only. 720x320 49 frames. FP32 and experimental BF16. Allow several minutes.
set "LAT=outputs\wan\bench\20261220-101020\c7-720x320x49-v19-1-r1.latents.pt"
if not "%~1"=="" set "LAT=%~1"
set "ANSWER="
set /p "ANSWER=Type YES to start: "
if /I not "%ANSWER%"=="YES" exit /b 1
"%NOVA_WAN_PY%" tools\wan_vae_bench.py --latents "%LAT%" --width 720 --height 320 --frames 49 --tiles 320x424 384x448 384x384 --precisions fp32 bf16 --run
set "RC=%ERRORLEVEL%"
pause
exit /b %RC%

