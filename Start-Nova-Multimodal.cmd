@echo off
rem Start-Nova-Multimodal.cmd [off ^| dflash ^| auto ^| ...]   Qwen4 (same modes as Start-Nova), Nova Monitor, multimodal controller.
chcp 65001 >nul
if not exist "%~dp0outputs\multimodal\logs" mkdir "%~dp0outputs\multimodal\logs"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\nova-multimodal.ps1" start %*
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" if not defined NOVA_NO_PAUSE pause
exit /b %CODE%
