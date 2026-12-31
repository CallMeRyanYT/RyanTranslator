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
"%PY%" -c "import torch,torchaudio; assert torch.__version__.startswith('2.8.0') and torch.version.cuda" 2>nul
if errorlevel 1 (
  "%PY%" -m pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
  if errorlevel 1 echo CUDA PyTorch unavailable. Trying standard wheels.
)
"%PY%" -m pip install -r requirements-dev.txt
if errorlevel 1 (
  echo Retrying with CPU llama.cpp.
  "%PY%" -c "from pathlib import Path;Path('.venv/requirements.txt').write_text(''.join(x for x in Path('requirements.txt').read_text().splitlines(True) if not x.startswith('llama-cpp-python')))" || exit /b 1
  "%PY%" -m pip install -r .venv\requirements.txt -r requirements-llama-cpu.txt pytest==8.4.2 ruff==0.14.10 pyinstaller==6.17.0 || exit /b 1
)
"%PY%" -c "import torch,torchaudio,soundfile,sentencepiece,accelerate,omegaconf,hydra,onnx,tqdm; from transformers import AutoModel" || exit /b 1
"%PY%" tools\cpu_backend.py
if errorlevel 1 echo CPU-only llama.cpp library unavailable. Local OPUS remains available.
if /i "%~1"=="--voice" (
  "%PY%" -m ryantranslator.voice_mic.runtime
  if errorlevel 1 echo Optional Silero and RVC runtime installation failed. Voice Studio will retry on first use.
)
"%PY%" -m pip install -r requirements-cuda.txt
if errorlevel 1 echo CUDA libraries unavailable. CPU mode remains available.
"%PY%" -m pip check || exit /b 1
"%PY%" -c "from ryantranslator.ai import detect_device; print('Inference device:',detect_device())" || exit /b 1
"%PY%" -m ryantranslator --self-test || exit /b 1
echo RyanTranslator is ready. Launch with run.bat.
