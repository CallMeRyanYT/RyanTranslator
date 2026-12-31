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
EXTRAS = "transformers==4.57.3 librosa==0.11.0 soundfile==0.13.1 numpy==2.2.6 huggingface-hub==0.36.0"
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
    ready = root / ".voice-2-ready"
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
        progress("Installing local speech and audio tools", 75)
        run(*base, *EXTRAS.split())
        ready.touch()
        return python


if __name__ == "__main__":
    print(prepare(lambda message, _: print(message, flush=True), Event()))


def prepare_rvc(python, progress, stop):
    """Extract only the network modules. The package entrypoint pulls a separate training stack."""
    root = python.parents[1]
    lib = root / "networks-0.1.5"
    with _install:
        if not (lib / ".ready").exists():
            progress("Installing RVC inference networks", 2)
            wheel = verified_download(
                "https://files.pythonhosted.org/packages/ab/3f/51045f6ea89ceda7026b89c1cfcac8f0128b1de00bfeb98ff29fba1def33/rvc_python-0.1.5-py3-none-any.whl",
                "d2dfd7e20e32062952382b0846979f5cde5f319266dee0599136349f5b521ab0",
                stop,
            )
            with zipfile.ZipFile(io.BytesIO(wheel)) as package:
                for path in package.namelist():
                    if path.startswith("rvc_python/lib/") and path.endswith(".py") or "LICENSE" in path:
                        package.extract(path, lib)
            (lib / ".ready").touch()
        if not (lib / ".faiss").exists():
            progress("Preparing optional index retrieval", 3)
            try:
                result = subprocess.run(
                    [
                        root.parent / "uv-0.8.22.exe",
                        "pip",
                        "install",
                        "--python",
                        python,
                        "--no-deps",
                        "faiss-cpu==1.12.0",
                    ],
                    creationflags=HIDDEN,
                    env=environment(),
                    timeout=100,
                    capture_output=True,
                )
                if not result.returncode:
                    (lib / ".faiss").touch()
            except (OSError, subprocess.TimeoutExpired):
                progress("Optional index retrieval unavailable", 4)
            check_cancelled(stop)
    return lib
