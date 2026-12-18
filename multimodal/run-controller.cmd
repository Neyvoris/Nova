@echo off
rem Keeps the Nova multimodal controller running (restarts after a crash) until Stop-Nova-Multimodal creates outputs\multimodal\STOP.
cd /d "%~dp0"
call "%~dp0..\tools\nova-env.cmd"
:loop
if exist "%~dp0..\outputs\multimodal\STOP" exit /b 0
"%NOVA_PYTHON%" -X faulthandler "%~dp0controller.py" >> "%~dp0..\outputs\multimodal\logs\controller-console.log" 2>&1
if exist "%~dp0..\outputs\multimodal\STOP" exit /b 0
echo %date% %time% controller exited with code %errorlevel%, restarting >> "%~dp0..\outputs\multimodal\logs\controller-console.log"
timeout /t 3 >nul
goto loop
