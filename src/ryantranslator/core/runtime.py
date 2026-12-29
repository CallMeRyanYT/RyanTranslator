"""Fetch NVIDIA's Windows wheels only for a CUDA-capable portable install."""

import ctypes
import hashlib
import logging
import shutil
import sys
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import requests

from ryantranslator.config import data_dir

# Pinned Windows wheels. Check the entire archive before extracting any native code.
_WHEELS = (
    (
        "cuda_runtime",
        "30/a5/a515b7600ad361ea14bfa13fb4d6687abf500adc270f19e89849c0590492/"
        "nvidia_cuda_runtime_cu12-12.8.90-py3-none-win_amd64.whl",
        "c0c6027f01505bfed6c3b21ec546f69c687689aad5f1a377554bc6ca4aa993a8",
    ),
    (
        "cublas",
        "70/61/7d7b3c70186fb651d0fbd35b01dbfc8e755f69fd58f817f3d0f642df20c3/"
        "nvidia_cublas_cu12-12.8.4.1-py3-none-win_amd64.whl",
        "47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af",
    ),
    (
        "cudnn",
        "d0/ea/636cda41b3865caa0d43c34f558167304acde3d2c5f6c54c00a550e69ecd/"
        "nvidia_cudnn_cu12-9.7.1.26-py3-none-win_amd64.whl",
        "7b805b9a4cf9f3da7c5f4ea4a9dff7baf62d1a612d6154a7e0d2ea51ed296241",
    ),
)


def has_gpu() -> bool:
    if sys.platform != "win32":
        return False
    try:
        driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        version = ctypes.c_int()
        return (
            driver.cuInit(0) == 0
            and driver.cuDriverGetVersion(ctypes.byref(version)) == 0
            and version.value >= 12000
        )
    except (OSError, AttributeError):
        return False


def _extract(archive: Path, target: Path, package: str, digest: str, stop) -> None:
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("Invalid NVIDIA wheel digest")
    with ZipFile(archive) as wheel:
        members = [
            n
            for n in wheel.namelist()
            if n.lower().endswith(".dll")
            and PurePosixPath(n).parent == PurePosixPath("nvidia", package, "bin")
        ]
        if not members:
            raise ValueError("Missing NVIDIA DLLs")
        for name in members:
            if stop.is_set():
                raise InterruptedError
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = archive.parent / dest.name
            with wheel.open(name) as src, temp.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            temp.replace(dest)
    (target / digest).write_text("\n".join(members), encoding="ascii")


def _download(archive, name, path, progress, stop):
    label = f"Downloading CUDA • {name}"
    primary = f"https://pypi.nvidia.com/nvidia-{name.replace('_', '-')}-cu12/{Path(path).name}"
    for url in (primary, "https://files.pythonhosted.org/packages/" + path):
        if stop.is_set():
            raise InterruptedError
        progress(label, 0)
        try:
            with requests.get(url, stream=True, timeout=(4, 8)) as response:
                response.raise_for_status()
                total = int(response.headers.get("Content-Length", 0))
                previous = -1
                with archive.open("wb") as f:
                    for chunk in response.iter_content(128 * 1024):
                        if stop.is_set():
                            raise InterruptedError
                        f.write(chunk)
                        percent = min(100, f.tell() * 100 // total) if total else 0
                        if percent != previous:
                            progress(label, percent)
                            previous = percent
            return
        except requests.RequestException:
            if url != primary:
                raise


def prepare_runtime(progress, stop) -> None:
    if not getattr(sys, "frozen", False) or not has_gpu():
        return
    root = data_dir() / "cuda"
    try:
        root.mkdir(parents=True, exist_ok=True)
        for name, path, digest in _WHEELS:
            manifest = root / digest
            if manifest.is_file():
                files = manifest.read_text(encoding="ascii").splitlines()
                if files and all((root / item).is_file() for item in files):
                    continue
            if stop.is_set():
                raise InterruptedError
            with TemporaryDirectory(dir=root) as tmp:
                archive = Path(tmp) / "runtime.whl"
                _download(archive, name, path, progress, stop)
                progress(f"Installing CUDA • {name}", 100)
                _extract(archive, root, name, digest, stop)
    except InterruptedError:
        raise
    except (OSError, ValueError, BadZipFile, requests.RequestException):
        logging.exception("CUDA runtime unavailable, continuing with CPU support")
        progress("CUDA download unavailable • continuing on CPU", 100)
