@echo off
setlocal
cd /d "%~dp0"
echo Balanced 960x960, 33 native frames to 129 at 16 fps. Experimental Sage INT8 + sparse + RIFE 4x.
set "NOVA_WAN_PY="
for /d %%D in ("%CD%\.omni-cache\environments-v2\wan-video-*") do if exist "%%~fD\Scripts\python.exe" set "NOVA_WAN_PY=%%~fD\Scripts\python.exe"
if not defined NOVA_WAN_PY (
 echo Wan Python environment missing.
 pause
 exit /b 1
)
if exist "%CD%\tools\rife\rife-ncnn-vulkan.exe" (
 set "NOVA_RIFE_DIR=%CD%\tools\rife"
 set "NOVA_RIFE_MODEL=rife-v4.6"
)
"%NOVA_WAN_PY%" tools\wan_interpolation.py
if not errorlevel 1 goto ready
if exist "tools\rife" (
 echo Check the error above. Existing RIFE folder preserved.
 pause
 exit /b 1
)
echo RIFE missing. Install official Windows release 20221029 locally? A supplied ZIP will be used if present.
choice /C YN
if errorlevel 2 exit /b 1
"%NOVA_WAN_PY%" tools\wan_install_rife.py %1
if errorlevel 1 (
 pause
 exit /b 1
)
:ready
set "ANSWER="
call Nova-Video-Benchmark.cmd --run --cases 11 --engines v19.3-balanced --fps 16 --profile detailed --stop-on-failure
