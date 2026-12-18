@echo off
rem Nova first-token latency benchmark on the real model. Mark runs it himself.
rem
rem   Nova-Latency-Benchmark.cmd [--mode r104-auto] [--only cold,second,...] [--media] [--yes]
rem
rem   mode:      a tools\nova-start.ps1 mode (default r104-auto = Round 10.4 latency build,
rem              Auto lookup + DFlash 2). Compare with --mode auto (Round 10.3 engine,
rem              same new bridge) to see what the engine part adds.
rem   scenarios: cold     cold start; the first greeting is sent while the model loads
rem              second   second greeting
rem              short    short conversation (5 turns)
rem              long     long conversation on a ~20K-token agent system prompt
rem              review   Hermes-style background self-review between turns, and a
rem                       user turn while a review runs
rem              prefix   new chat with the same system prompt
rem              restore  stop Nova, start it again, continue the chat (snapshot restore)
rem              swap     release and restore the text model via the media controller
rem              media    first message after a real image job (only with --media)
rem   --yes      restart a running Nova without asking (cold and restore need a restart)
rem   NOVA_START_INCREMENTAL=256 or auto   short-prompt threshold for an A/B run
rem
rem It starts, stops and restarts Nova itself (Stop-Nova is not needed first).
rem Results: bench\latency\runs\latency-<time>.md and .json; the Nova Monitor
rem (http://127.0.0.1:8765) shows the breakdown of every request live.
setlocal
call "%~dp0tools\nova-env.cmd"
set "PY=%NOVA_PYTHON%"
if exist "%~dp0chat\NOVA_OFF" (
    echo Nova is switched off: chat\NOVA_OFF exists.
    goto :fail
)
if not exist "%PY%" (
    echo Python not found: %PY%
    goto :fail
)
chcp 65001 >nul
"%PY%" -I -u "%~dp0bench\latency\latency_bench.py" %*
if errorlevel 1 goto :fail
echo.
if not defined NOVA_NO_PAUSE pause
exit /b 0
:fail
if not defined NOVA_NO_PAUSE pause
exit /b 1
