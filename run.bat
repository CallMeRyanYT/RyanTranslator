@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Run setup.bat first.
  pause
  exit /b 1
)
set "PYTHONPATH=%CD%\src"
set "PYTHONUTF8=1"
set "TOKENIZERS_PARALLELISM=false"
start "" ".venv\Scripts\pythonw.exe" -m ryantranslator
