@echo off
rem Checks every piece of Nova multimodal without loading any model. Add -Tests to run the model-free test suite.
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\nova-multimodal.ps1" diag %*
pause
