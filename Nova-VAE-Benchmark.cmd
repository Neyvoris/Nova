@echo off
setlocal
cd /d "%~dp0"
set "NOVA_WAN_PY="
for /d %%D in ("%CD%\.omni-cache\environments-v2\wan-video-*") do if exist "%%~fD\Scripts\python.exe" set "NOVA_WAN_PY=%%~fD\Scripts\python.exe"
if not defined NOVA_WAN_PY (
  echo Wan Python environment not found. Run the existing Wan setup first.
  exit /b 1
)
if "%~1"=="" (
  echo Usage: Nova-VAE-Benchmark.cmd "path-to-latents.pt" --run
  echo Without --run this only prints the test plan.
  exit /b 1
)
"%NOVA_WAN_PY%" tools\wan_vae_bench.py --latents %*
pause
