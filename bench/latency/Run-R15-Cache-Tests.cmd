@echo off
rem Round 11: model-free tests of the exact context cache (bridge + fake r15
rem engine, port 18796). Never starts the real model, never touches chat\states.
setlocal
call "%~dp0..\..\tools\nova-env.cmd"
set "PY=%NOVA_PYTHON%"
"%PY%" -I -u "%~dp0r15_cache_test.py"
set "CODE=%ERRORLEVEL%"
if not defined NOVA_NO_PAUSE pause
exit /b %CODE%
