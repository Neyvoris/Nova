@echo off
setlocal
cd /d "%~dp0"
call "%~dp0tools\nova-env.cmd"
if not defined UV_CACHE_DIR set "UV_CACHE_DIR=%CD%\.omni-cache"
uv run --no-project --python 3.12 tools\wan_chain.py --pick %*
if errorlevel 1 goto failed
pause
exit /b 0
:failed
echo Stopped. See the message above.
pause
exit /b 1
