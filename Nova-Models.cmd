@echo off
rem Nova local models menu: Qwen4 text, Qwen Image, Wan 2.2 video. Start, make images and videos, status, stop.
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\nova-models.ps1"
