@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%CD%\src"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" tools\cpu_backend.py || exit /b 1
"%PY%" -m PyInstaller --clean --noconfirm RyanTranslator.spec || exit /b 1
"%PY%" tools\archive.py || exit /b 1
