@echo off
rem Read-only state of Nova.
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\nova-diagnostics.ps1" %*
set "CODE=%ERRORLEVEL%"
if not defined NOVA_NO_PAUSE pause
exit /b %CODE%
