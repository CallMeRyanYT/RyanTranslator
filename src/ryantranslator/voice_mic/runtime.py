"""On-demand, versioned voice environment for source and portable installs."""

import hashlib
import io
import os
import subprocess
import sys
import zipfile
from threading import Event, Lock

import requests

from ryantranslator.ai.models import check_cancelled
from ryantranslator.config import data_dir

UV = (
    "https://files.pythonhosted.org/packages/38/82/94f08992eeb193dc3d5baac437d1867cd37f040f34c7b1a4b1bde2bc4b4b/"
    "uv-0.8.22-py3-none-win_amd64.whl"
)
UV_HASH = "cda349c9ea53644d8d9ceae30db71616b733eb5330375ab4259765aef494b74e"
EXTRAS = (
    "transformers==4.57.3 accelerate==1.12.0 librosa==0.11.0 soundfile==0.13.1 "
    "sox==1.5.0 onnxruntime==1.23.2 einops==0.8.1 numpy==2.2.6 huggingface-hub==0.36.0"
)
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_install = Lock()


def environment():
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__"):
        env.pop(key, None)
    # Avoid inheriting the frozen app's CTranslate2 DLLs in the Torch interpreter.
    env["PATH"] = os.pathsep.join(
        p
        for p in env.get("PATH", "").split(os.pathsep)
        if not p.lower().startswith(str(data_dir() / "cuda").lower())
        and not (getattr(sys, "frozen", False) and p.lower().startswith(sys._MEIPASS.lower()))
    )
    env.update(PYTHONUTF8="1", PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    return env


def verified_download(url, digest, stop, limit=55 * 1024 * 1024):
    chunks = bytearray()
    with requests.get(url, stream=True, timeout=(8, 30)) as response:
        response.raise_for_status()
        for chunk in response.iter_content(262144):
            check_cancelled(stop)
            chunks.extend(chunk)
            if len(chunks) > limit:
                raise OSError("Unexpected voice download size")
    if hashlib.sha256(chunks).hexdigest() != digest:
        raise OSError("Voice download failed verification")
    return chunks


def prepare(progress, stop):
    root = data_dir() / "voice-runtime"
    python = root / "Scripts" / "python.exe"
    ready = root / ".qwen-0.1.1-ready"
    with _install:
        check_cancelled(stop)
        if ready.exists() and python.is_file():
            return python
        progress("Preparing the isolated voice runtime", 0)
        root.parent.mkdir(parents=True, exist_ok=True)
        uv = root.parent / "uv-0.8.22.exe"
        wheel = verified_download(UV, UV_HASH, stop)
        with zipfile.ZipFile(io.BytesIO(wheel)) as package:
            path = next(n for n in package.namelist() if n.endswith("/uv.exe"))
            uv.write_bytes(package.read(path))
        log = root.parent / "voice-install.log"

        def run(*args):
            check_cancelled(stop)
            with log.open("ab") as output:
                process = subprocess.Popen(
                    [uv, *args],
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=output,
                    env=environment(),
                    creationflags=HIDDEN,
                )
                while process.poll() is None:
                    if stop.wait(0.1):
                        process.terminate()
                        process.wait()
                        raise InterruptedError
                if process.returncode:
                    raise RuntimeError(f"Voice installation failed. See {log}")

        if not python.exists():
            run("venv", "--managed-python", "--python", "3.11", "--allow-existing", root)
        base = ["pip", "install", "--python", python]
        progress("Installing Qwen speech libraries", 5)
        run(*base, "--no-deps", "qwen-tts==0.1.1")
        progress("Installing PyTorch • first setup may take several minutes", 10)
        try:
            from ryantranslator.ai.device import _gpu_name

            if _gpu_name() == "GPU":
                raise OSError
            run(
                *base,
                "torch==2.8.0+cu128",
                "torchaudio==2.8.0+cu128",
                "--index",
                "https://download.pytorch.org/whl/cu128",
                "--index-strategy",
                "unsafe-best-match",
            )
        except (OSError, RuntimeError, AttributeError):
            check_cancelled(stop)
            progress("Installing CPU PyTorch", 15)
            run(
                *base,
                "torch==2.8.0+cpu",
                "torchaudio==2.8.0+cpu",
                "--index",
                "https://download.pytorch.org/whl/cpu",
                "--index-strategy",
                "unsafe-best-match",
            )
        progress("Installing voice tokenizer and audio tools", 75)
        run(*base, *EXTRAS.split())
        ready.touch()
        return python


if __name__ == "__main__":
    print(prepare(lambda message, _: print(message, flush=True), Event()))
