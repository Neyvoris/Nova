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
echo CUDA synthetic attention test, no Wan weights. Allow several minutes. Includes approximate INT8.
set "ANSWER="
set /p "ANSWER=Type YES to start: "
if /I not "%ANSWER%"=="YES" exit /b 1
"%NOVA_WAN_PY%" tools\wan_attention_bench.py --run %*
set "RC=%ERRORLEVEL%"
pause
exit /b %RC%

