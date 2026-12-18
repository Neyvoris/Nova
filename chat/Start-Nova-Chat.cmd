@echo off
rem Starts the Nova chat bridge + engine on http://127.0.0.1:18790 (log: chat\nova_chat.log)
cd /d "%~dp0"
rem Off switch: while chat\NOVA_OFF exists nothing (Nova Desktop, agents, shortcuts) can start the model.
if exist "%~dp0NOVA_OFF" (
  echo %date% %time% start refused: chat\NOVA_OFF exists>> "%~dp0nova_chat.log"
  exit /b 0
)
if not defined NOVA_CHAT_CONTEXT set NOVA_CHAT_CONTEXT=131072
call "%~dp0..\tools\nova-env.cmd"
"%NOVA_PYTHON%" -I -u "%~dp0nova_chat.py" >> "%~dp0nova_chat.log" 2>&1
