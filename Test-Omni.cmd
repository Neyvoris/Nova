@echo off
setlocal
cd /d "%~dp0"
call "%~dp0tools\nova-env.cmd"
if not defined UV_CACHE_DIR set "UV_CACHE_DIR=%CD%\.omni-cache"
powershell.exe -NoProfile -Command "if (Get-Process nova_serve -ErrorAction SilentlyContinue) { Write-Host 'Stop Nova before this test.'; exit 1 }"
if errorlevel 1 goto failed
uv run --no-project --python 3.12 --script tools\test_omni.py
if errorlevel 1 goto failed
pause
exit /b 0
:failed
echo Test stopped. See the message above.
pause
exit /b 1
