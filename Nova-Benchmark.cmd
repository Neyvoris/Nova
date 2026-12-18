@echo off
rem Nova benchmark on the real model. Mark runs it himself.
rem
rem   Nova-Benchmark.cmd [configs] [scenarios] [reps] [new tokens] [options]
rem
rem   defaults:  r103-off,r103-dflash,r103-auto   code,chat,cpp   3   512   --order rotate
rem   configs:   r103-off r103-dflash r103-auto r103-auto-oldstats
rem              fix-off fix-dflash fix-auto r10-off r10-dflash r10-auto r9
rem   scenarios: chat code cpp reason ctx4k ctx16k long26 long47 ctx64k ctx128k web
rem   options:   --order fixed^|rotate^|reverse^|"code,chat/chat,code"   scenario order per rep
rem              --fresh   new engine instance for every scenario (no carried-over state)
rem              --diag    log top-2 logit margins per token (first-divergence report)
rem              --env NAME=VALUE   extra engine environment variable (repeatable)
rem
rem   From PowerShell put comma lists in quotes, otherwise PowerShell turns them into arrays:
rem     .\Nova-Benchmark.cmd "r103-off,r103-dflash,r103-auto" "code,chat,cpp" 3 512 --diag
rem
rem All arguments go to serve_bench.py unchanged (%%*), so commas inside lists survive.
setlocal
call "%~dp0tools\nova-env.cmd"
set "PY=%NOVA_PYTHON%"
set "BENCH=%~dp0bench\r10fix\serve_bench.py"
if exist "%~dp0chat\NOVA_OFF" (
    echo Nova is switched off: chat\NOVA_OFF exists.
    goto :fail
)
tasklist /FI "IMAGENAME eq nova_serve.exe" 2>nul | find /I "nova_serve.exe" >nul
if not errorlevel 1 (
    echo Nova is running. Run Stop-Nova.cmd first, the benchmark starts its own engines.
    goto :fail
)
if not exist "%PY%" (
    echo Python 3.12 not found: %PY%
    goto :fail
)
if not exist "%BENCH%" (
    echo Benchmark script not found: %BENCH%
    goto :fail
)
"%PY%" "%BENCH%" --cmd %* --env NOVA_PASS_PROFILE=1
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (
    echo Results: %~dp0bench\r10fix\runs  ^(newest folder, see summary.txt^)
) else (
    echo Benchmark stopped with code %RC%.
)
if not defined NOVA_NO_PAUSE pause
exit /b %RC%

:fail
if not defined NOVA_NO_PAUSE pause
exit /b 1
