@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src"
".venv\Scripts\python.exe" -m ryantranslator %*
if errorlevel 1 (
  pause
  exit /b 1
)
