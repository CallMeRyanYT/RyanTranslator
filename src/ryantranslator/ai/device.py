"""Find CUDA 12 wheel DLLs in source and portable installations."""

import ctypes
import logging
import os
import sys
import sysconfig
from pathlib import Path

from ryantranslator.config import data_dir

_dll_dirs = {}
_log = logging.getLogger(__name__)
_RUNTIME = (
    "cudart64_12.dll",
    "cublasLt64_12.dll",
    "cublas64_12.dll",
    "cudnn64_9.dll",
    "cudnn_graph64_9.dll",
    "cudnn_ops64_9.dll",
    "cudnn_cnn64_9.dll",
)


def setup_cuda() -> None:
    """Keep handles alive. CTranslate2 also resolves late-loaded DLLs through PATH."""
    if os.name != "nt":
        return
    roots = [data_dir() / "cuda"]
    if getattr(sys, "frozen", False):
        roots.insert(0, Path(sys._MEIPASS))
    else:
        roots.insert(0, Path(sysconfig.get_path("purelib")))

    added = []
    for root in roots:
        for package in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc", "nvjitlink"):
            directory = root / "nvidia" / package / "bin"
            if directory in _dll_dirs or not directory.is_dir():
                continue
            try:
                _dll_dirs[directory] = os.add_dll_directory(str(directory))
                added.append(str(directory))
            except OSError:
                _log.warning("Cannot load CUDA DLLs from %s", directory)
    if added:
        os.environ["PATH"] = os.pathsep.join([*added, os.environ.get("PATH", "")])


def _gpu_name() -> str:
    driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    device = ctypes.c_int()
    name = ctypes.create_string_buffer(256)
    driver.cuInit.argtypes = [ctypes.c_uint]
    driver.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    driver.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    if (
        driver.cuInit(0)
        or driver.cuDeviceGet(ctypes.byref(device), 0)
        or driver.cuDeviceGetName(name, len(name), device)
    ):
        return "GPU"
    return (
        name.value.decode(errors="replace").removeprefix("NVIDIA GeForce ").removesuffix(" Laptop GPU")
    )


def detect_device() -> str:
    setup_cuda()
    import ctranslate2

    try:
        if not ctranslate2.get_cuda_device_count():
            return "CPU"
        if "int8_float16" not in ctranslate2.get_supported_compute_types("cuda"):
            return "CPU"
        if os.name == "nt":
            # The CT2 wheel includes only cuDNN's loader. Missing component
            # DLLs can cause a native abort before Python can catch an error.
            for library in _RUNTIME:
                ctypes.WinDLL(library)
            return f"CUDA: {_gpu_name()}"
        return "CUDA: GPU"
    except (OSError, RuntimeError, ValueError) as exc:
        _log.warning("CUDA is unavailable, using CPU int8: %s", exc)
        return "CPU"
