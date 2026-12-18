@echo off
rem Check how a web page looks, as text (for models that cannot see images).
rem Usage: check-site <file path or URL>
chcp 65001 >nul
node "%~dp0check-site.mjs" %*
