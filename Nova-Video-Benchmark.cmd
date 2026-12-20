@echo off
rem Nova video benchmark (Round V10). Without arguments: DRY RUN, prints the plan and ESTIMATES only.
rem   Nova-Video-Benchmark.cmd                        dry run of all 6 cases
rem   Nova-Video-Benchmark.cmd --run --cases 1        REAL run of case 1 (416x240x17), baseline + optimized
rem   Nova-Video-Benchmark.cmd --run --cases 1,2,3,4 --repeat 2    cold + warm runs
rem   Nova-Video-Benchmark.cmd --run --engines baseline,optimized,optimized-custom-stream
rem   Nova-Video-Benchmark.cmd --compare outputs\wan\bench\<folder>
rem A real run loads the 14.5 GB Wan A14B experts and keeps the GPU busy for minutes to hours.
rem Stop Nova multimodal (video jobs) first; the text engine is unloaded by the controller only for queued jobs.
rem Round V16: while a run works, this window shows a live dashboard (stages, step, block, VAE tile, GPU/VRAM/RAM,
rem elapsed, remaining, finish time). Set NOVA_LIVE=plain for one status line every few seconds, NOVA_LIVE=off
rem for none, NOVA_ASCII=1 for ASCII frames. Ctrl+C stops the current run cleanly (then answer N to keep the
rem window). The full engine log of every run is in the bench folder (<run>.log).
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not defined UV_CACHE_DIR set "UV_CACHE_DIR=%CD%\.omni-cache"
if not "%~1"=="" goto args
rem Double-click: show the plan, then offer a real run of one case.
uv run --no-project --python 3.12 --script tools\wan_bench.py
echo.
echo Cases: 1=416x240x17  2=832x480x17  3=832x480x49  4=832x480x81  5=1280x720x49  6=1280x720x81  7=720x320x49  8=720x320x17
echo Case 1 runs the old and the new engine and compares them. Cases 2-6 run only the new engine.
set "CASE="
set /p "CASE=Case number to run FOR REAL (Enter = quit): "
if "%CASE%"=="" exit /b 0
set "ENGINES=optimized"
if "%CASE%"=="1" set "ENGINES=baseline,optimized"
set "ARGS=--run --cases %CASE% --engines %ENGINES%"
goto confirm
:args
set "ARGS=%*"
echo %* | findstr /C:"--run" >nul
if errorlevel 1 goto run
:confirm
echo.
echo REAL benchmark requested: %ARGS%
echo This loads Wan 2.2 A14B on the GPU. Make sure no other video job is running.
set /p "ANSWER=Type YES to start: "
if /I not "%ANSWER%"=="YES" (
  echo Cancelled.
  pause
  exit /b 1
)
:run
uv run --no-project --python 3.12 --script tools\wan_bench.py %ARGS%
if errorlevel 1 goto failed
echo.
echo Benchmark finished (summary above). Press any key to close this window.
pause >nul
exit /b 0
:failed
echo.
echo Stopped. See the message above. Press any key to close this window.
pause >nul
exit /b 1
