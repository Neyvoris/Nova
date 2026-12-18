@echo off
setlocal
set "NOVA_OMNI_EDIT=1"
set "NOVA_OMNI_INPUT=%~1"
call "%~dp0Test-Omni.cmd"
exit /b %errorlevel%
