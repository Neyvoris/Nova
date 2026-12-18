@echo off
rem Start-Nova.cmd [off ^| dflash ^| auto ^| r104-off ^| r104-dflash ^| r104-auto ^| r102-off ^| r102-dflash ^| r102-auto ^| old]   default: off (Round 10.3). NOVA_NO_PAUSE=1 for scripts.
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\nova-start.ps1" %*
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" if not defined NOVA_NO_PAUSE pause
exit /b %CODE%
