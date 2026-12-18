@echo off
rem Latency round: model-free tests of the chat bridge against a fake r10.4
rem engine (fake_engine_r104.py) on port 18797. Never starts the real model and
rem never touches chat\states or a running Nova.
setlocal
call "%~dp0..\..\tools\nova-env.cmd"
set "PY=%NOVA_PYTHON%"
"%PY%" -I -u "%~dp0latency_test.py"
set "CODE=%ERRORLEVEL%"
if not defined NOVA_NO_PAUSE pause
exit /b %CODE%
