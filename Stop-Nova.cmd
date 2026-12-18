@echo off
rem Stops Nova in order (saves the open chat first). The monitor stays on.
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\nova-stop.ps1" %*
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" if not defined NOVA_NO_PAUSE pause
exit /b %CODE%
