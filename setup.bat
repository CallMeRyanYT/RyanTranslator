@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
py -3.11 -m venv .venv
if errorlevel 1 (
  echo Install Python 3.11 x64 with the py launcher from python.org, then rerun setup.bat.
  exit /b 1
)
:install
set "PY=.venv\Scripts\python.exe"
set "PYTHONPATH=%CD%\src"
"%PY%" -c "import sys; assert sys.version_info >= (3,11) and sys.maxsize > 2**32, 'Python 3.11+ x64 is required'" || exit /b 1
"%PY%" -m pip install --upgrade pip || exit /b 1
"%PY%" -m pip install -r requirements-dev.txt || exit /b 1
"%PY%" -m pip install -r requirements-cuda.txt
if errorlevel 1 echo CUDA libraries unavailable. CPU mode remains available.
"%PY%" -m pip check || exit /b 1
"%PY%" -c "from ryantranslator.ai import detect_device; print('Inference device:',detect_device())" || exit /b 1
"%PY%" -m ryantranslator --self-test || exit /b 1
echo RyanTranslator is ready. Launch with run.bat.
