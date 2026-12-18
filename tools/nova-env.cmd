@echo off
rem Loads nova.config.json into the calling cmd window: NOVA_HOME, NOVA_MODELS_DIR, NOVA_PYTHON,
rem NOVA_MODEL, NOVA_DFLASH_MODEL, QWEN_IMAGE_ROOT, WAN_ROOT, NOVA_UV (and uv on PATH).
rem Usage from a launcher:  call "%~dp0tools\nova-env.cmd"
set "NOVA_ENV_TMP=%TEMP%\nova-env-%RANDOM%%RANDOM%.cmd"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0nova-env.ps1" "%NOVA_ENV_TMP%"
if errorlevel 1 (
  echo Could not read the Nova configuration.
  set "NOVA_ENV_TMP="
  exit /b 1
)
call "%NOVA_ENV_TMP%"
del "%NOVA_ENV_TMP%" >nul 2>&1
set "NOVA_ENV_TMP="
if not "%NOVA_CONFIGURED%"=="1" echo Nova is not configured yet: run Install-Nova.cmd first ^(it asks for your models folder^).
exit /b 0
