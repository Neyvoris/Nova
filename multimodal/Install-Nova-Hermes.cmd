@echo off
rem Installs the Nova local image/video plugins into Hermes (config.yaml backup is kept). Add --remove to undo, --check to inspect.
chcp 65001 >nul
for /f "usebackq delims=" %%P in (`powershell -NoProfile -Command "(Get-ChildItem $env:LOCALAPPDATA\hermes\installs -Recurse -Filter facts.json | Select-Object -First 1 | Get-Content -Raw | ConvertFrom-Json).packages.venv.environment"`) do set "HPY=%%P\Scripts\python.exe"
"%HPY%" "%~dp0hermes\install_hermes.py" %*
pause
