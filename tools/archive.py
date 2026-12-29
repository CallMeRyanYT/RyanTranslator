"""Smoke-test the portable app and archive exactly one versioned directory."""

import hashlib
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

from ryantranslator import __version__

dist = Path("dist")
app = dist / "RyanTranslator"
exe = app / "RyanTranslator.exe"
with tempfile.TemporaryDirectory() as tmp:
    result = subprocess.run(
        [str(exe), "--self-test"],
        timeout=90,
        env={**os.environ, "APPDATA": tmp, "PYTHONPATH": "", "QT_QPA_PLATFORM": "offscreen"},
    )
    log = Path(tmp) / "RyanTranslator" / "RyanTranslator.log"
    report = log.read_text(encoding="utf-8") if log.exists() else ""
    print(report)
    if result.returncode or "Self-test passed" not in report:
        raise SystemExit(f"Packaged smoke test failed ({result.returncode})")
archive = dist / f"RyanTranslator-v{__version__}-win64.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as out:
    for file in sorted(app.rglob("*")):
        if file.is_file():
            if file.name == "model.bin" or "nvidia" in file.parts:
                raise SystemExit(f"Unexpected runtime download bundled: {file}")
            out.write(file, file.relative_to(dist))
with archive.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
line = f"{digest}  {archive.name}\n"
(dist / "SHA256SUMS.txt").write_text(line, encoding="ascii", newline="\n")
print(line)
