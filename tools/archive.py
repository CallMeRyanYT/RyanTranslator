"""Smoke-test the portable app, build Setup.exe and ZIP, and write SHA256SUMS.txt."""

import hashlib
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from ryantranslator import __version__

sys.path.insert(0, str(Path(__file__).resolve().parent))
from installer import build_setup  # noqa: E402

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

setup_exe = build_setup(version=__version__, source_dir=app, output_dir=dist)

lines = []
for artifact in (setup_exe, archive):
    with artifact.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    lines.append(f"{digest}  {artifact.name}\n")

checksums = "".join(lines)
(dist / "SHA256SUMS.txt").write_text(checksums, encoding="ascii", newline="\n")
print(checksums)
