@echo off
rem Nova installer: checks this PC (GPU, RAM, Rust, CUDA, MSVC, Python, uv), asks for your models folder,
rem writes nova.config.json and builds the engine. Options: -ModelsDir D:\Models  -Yes  -DryRun  -CheckOnly  -SkipBuild  -Cpu
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\install.ps1" %*
set "CODE=%ERRORLEVEL%"
if not defined NOVA_NO_PAUSE pause
exit /b %CODE%
