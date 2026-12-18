@echo off
rem Keeps the monitor server running; crash details go to server.log.
call "%~dp0..\tools\nova-env.cmd"
:loop
"%NOVA_PYTHON%" -I -X faulthandler "%~dp0server.py" >> "%~dp0server.log" 2>&1
echo %date% %time% server exited with code %errorlevel%, restarting >> "%~dp0server.log"
timeout /t 2 >nul
goto loop
