# PyInstaller provides Analysis, PYZ, EXE, COLLECT and SPECPATH.
from pathlib import Path
from runpy import run_path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata
from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo,
    StringFileInfo,
    StringStruct,
    StringTable,
    VarFileInfo,
    VarStruct,
    VSVersionInfo,
)

root = Path(SPECPATH)
version = run_path(str(root / "src/ryantranslator/__init__.py"))["__version__"]
numbers = (*map(int, version.split(".")), 0)
info = VSVersionInfo(
    ffi=FixedFileInfo(filevers=numbers, prodvers=numbers, fileType=1, OS=0x40004),
    kids=[
        StringFileInfo(
            [
                StringTable(
                    "040904B0",
                    [
                        StringStruct("CompanyName", "CallMeRyanYT"),
                        StringStruct("ProductName", "RyanTranslator"),
                        StringStruct("FileDescription", "RyanTranslator live subtitles"),
                        StringStruct("OriginalFilename", "RyanTranslator.exe"),
                        StringStruct("FileVersion", version),
                        StringStruct("ProductVersion", version),
                    ],
                )
            ]
        ),
        VarFileInfo([VarStruct("Translation", [1033, 1200])]),
    ],
)
datas = [
    ("src/ryantranslator/config/*.json", "ryantranslator/config"),
    ("src/ryantranslator/ai/gigaam_worker.py", "ryantranslator/ai"),
    ("src/ryantranslator/voice_mic/rvc_engine.py", "ryantranslator/voice_mic"),
    ("src/ryantranslator/voice_mic/worker.py", "ryantranslator/voice_mic"),
    (".cache/llama-cpu/*.dll", "llama-cpu"),
    ("assets/mark.svg", "assets"),
    ("assets/check.svg", "assets"),
    ("assets/chevron.svg", "assets"),
    ("assets/RyanTranslator.ico", "assets"),
    ("LICENSE", "licenses/RyanTranslator"),
    ("THIRD_PARTY.md", "licenses"),
    ("licenses/*.txt", "licenses"),
]
datas += collect_data_files("faster_whisper", includes=["assets/*.onnx"])
for package in (
    "llama-cpp-python",
    "sounddevice",
    "edge-tts",
    "aiohttp",
    "jinja2",
    "diskcache",
    "faster-whisper",
    "ctranslate2",
    "huggingface-hub",
    "tokenizers",
    "onnxruntime",
    "sentencepiece",
    "deep-translator",
    "soxr",
    "pyaudiowpatch",
    "PySide6-Essentials",
    "shiboken6",
    "numpy",
    "av",
    "psutil",
    "requests",
    "httpx",
    "h2",
    "packaging",
):
    datas += copy_metadata(package)

binaries = (
    collect_dynamic_libs("llama_cpp")
    + collect_dynamic_libs("ctranslate2")
    + collect_dynamic_libs("onnxruntime")
)
a = Analysis(
    ["src/ryantranslator/__main__.py"],
    pathex=[str(root / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        "onnxruntime.capi._pybind_state",
        "PySide6.QtSvg",
        "huggingface_hub.file_download",
        "llama_cpp.llama_chat_format",
    ],
    excludes=[
        "torch",
        "torchaudio",
        "transformers",
        "accelerate",
        "tensorflow",
        "jax",
        "IPython",
        "tkinter",
        "pytest",
        "nvidia",
        "PySide6.QtWebEngineCore",
        "matplotlib",
        "pandas",
        "scipy",
        "sympy",
    ],
    noarchive=False,
)
# Keep each llama.cpp backend in its own directory. Flat duplicate DLLs
# would shadow the GPU build when Windows resolves transitive dependencies.
a.binaries = [
    entry
    for entry in a.binaries
    if entry[0].lower()
    not in {"ggml-base.dll", "ggml-cpu.dll", "ggml-vulkan.dll", "ggml.dll", "llama.dll", "mtmd.dll"}
]
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="RyanTranslator",
    debug=False,
    strip=False,
    upx=False,
    console=False,
    icon="assets/RyanTranslator.ico",
    version=info,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="RyanTranslator")
