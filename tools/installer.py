"""Locate Inno Setup 6 (ISCC.exe) and compile RyanTranslator-vX.Y.Z-Setup.exe."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from ryantranslator import __version__


def find_iscc() -> Path | None:
    """Return the path to Inno Setup 6's ISCC.exe if installed."""
    on_path = shutil.which("ISCC.exe") or shutil.which("iscc")
    if on_path:
        return Path(on_path)
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Inno Setup 6"
        / "ISCC.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Inno Setup 6" / "ISCC.exe",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def build_setup(
    *,
    version: str = __version__,
    source_dir: Path | None = None,
    output_dir: Path | None = None,
    script: Path | None = None,
) -> Path:
    """Compile the Windows Setup.exe installer and return its path."""
    iscc = find_iscc()
    if iscc is None:
        raise FileNotFoundError(
            "Inno Setup 6 (ISCC.exe) not found. Install Inno Setup 6 to build Setup.exe."
        )
    root = Path(__file__).resolve().parent.parent
    iss = (script or root / "installer" / "RyanTranslator.iss").resolve()
    src = (source_dir or root / "dist" / "RyanTranslator").resolve()
    out = (output_dir or root / "dist").resolve()
    if not (src / "RyanTranslator.exe").is_file():
        raise FileNotFoundError(f"Built app not found at {src / 'RyanTranslator.exe'}")

    cmd = [
        str(iscc),
        "/Qp",
        f"/DAppVersion={version}",
        f"/DSourceDir={src}",
        f"/DOutputDir={out}",
        str(iss),
    ]
    result = subprocess.run(cmd, check=False)
    if result.returncode:
        raise SystemExit(f"Inno Setup compilation failed ({result.returncode})")
    installer = out / f"RyanTranslator-v{version}-Setup.exe"
    if not installer.is_file():
        raise FileNotFoundError(f"Expected installer not created: {installer}")
    return installer


if __name__ == "__main__":
    print(build_setup())
