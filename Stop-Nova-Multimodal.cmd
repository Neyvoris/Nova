@echo off
rem Stops the multimodal controller (cancels jobs, ends workers) and Qwen4 (saves the chat). The monitor stays on.
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\nova-multimodal.ps1" stop
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" if not defined NOVA_NO_PAUSE pause
exit /b %CODE%
