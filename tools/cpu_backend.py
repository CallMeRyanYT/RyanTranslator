"""Keep a CPU-only native backend available without any Vulkan loader."""

import hashlib
import shutil
import subprocess
import sys
import sysconfig
import zipfile
from pathlib import Path

path = Path(".cache/llama-cpu")
path.mkdir(parents=True, exist_ok=True)
requirements = Path("requirements-llama-cpu.txt")
expected = requirements.read_text(encoding="utf8").strip().split("#sha256=")[1]
subprocess.run(
    [sys.executable, "-m", "pip", "download", "--no-deps", "-d", path, "-r", requirements], check=True
)
wheel = next(f for f in path.glob("*.whl") if hashlib.sha256(f.read_bytes()).hexdigest() == expected)
with zipfile.ZipFile(wheel) as archive:
    for filename in archive.namelist():
        if filename.startswith("llama_cpp/lib/") and filename.endswith(".dll"):
            (path / Path(filename).name).write_bytes(archive.read(filename))
# The CPU wheel's ggml-cpu kernel requires AVX-512 on Windows. The same
# release's Vulkan wheel ships the AVX2-compatible CPU kernel, independent
# of vulkan-1.dll. Keep the CPU-only dispatch library from the CPU build.
installed = Path(sysconfig.get_path("purelib")) / "llama_cpp" / "lib"
if (installed / "ggml-vulkan.dll").exists():
    shutil.copyfile(installed / "ggml-cpu.dll", path / "ggml-cpu.dll")
if not (path / "llama.dll").exists():
    raise SystemExit("Missing CPU library")
