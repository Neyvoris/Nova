@echo off
rem Qwen Image 2.1 with a prompt of any length.
rem   Double-click: new image.   Drag an image onto this file: edit that image.
rem Notepad opens outputs\omni\prompt.txt: paste the whole prompt, save (Ctrl+S), then press Enter in this window.
setlocal
chcp 65001 >nul
cd /d "%~dp0"
call "%~dp0tools\nova-env.cmd"
if not defined UV_CACHE_DIR set "UV_CACHE_DIR=%CD%\.omni-cache"
powershell.exe -NoProfile -Command "if (Get-Process nova_serve -ErrorAction SilentlyContinue) { Write-Host 'Stop Nova first (Stop-Nova.cmd): Qwen4 and Qwen Image cannot share the GPU.'; exit 1 }"
if errorlevel 1 goto failed
if not exist "outputs\omni" mkdir "outputs\omni"
set "NOVA_OMNI_PROMPT_FILE=%CD%\outputs\omni\prompt.txt"
if not exist "%NOVA_OMNI_PROMPT_FILE%" type nul > "%NOVA_OMNI_PROMPT_FILE%"
if not "%~1"=="" (
  set "NOVA_OMNI_EDIT=1"
  set "NOVA_OMNI_INPUT=%~1"
  echo Editing: %~1
)
echo.
echo Notepad is opening prompt.txt. Paste your whole prompt there and press Ctrl+S.
echo (The last prompt is kept there, so you can change it and run again.)
rem Windows 11 Notepad opens files as tabs in one long-lived window, so waiting for it never ends: wait for Enter.
start "" notepad.exe "%NOVA_OMNI_PROMPT_FILE%"
echo.
pause>nul|set /p "=When the prompt is saved, come back here and press Enter... "
echo.
for %%A in ("%NOVA_OMNI_PROMPT_FILE%") do if %%~zA==0 (echo The prompt is empty. Nothing to do. & goto failed)
echo.
set "NOVA_OMNI_SIZE="
set /p "NOVA_OMNI_SIZE=Size in pixels - Enter = 1024, or type 768 or 512 (faster): "
if not defined NOVA_OMNI_SIZE set "NOVA_OMNI_SIZE=1024"
uv run --no-project --python 3.12 --script tools\test_omni.py
if errorlevel 1 goto failed
pause
exit /b 0
:failed
echo Stopped. See the message above.
pause
exit /b 1
