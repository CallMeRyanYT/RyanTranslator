"""Validate exports before replacing the user's active profile."""

import hashlib
import math
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import soxr


def select(names):
    usable = [n for n in names if not re.match(r"^[gd]_", Path(n).name, re.I)]
    if len(usable) != 1:
        raise ValueError(
            "Select one exported Applio inference .pth. G_ and D_ files are training checkpoints."
        )
    return usable[0]


def install(source, index, folder, validate):
    source = Path(source)
    folder.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        staged = Path(tmp) / "profile"
        staged.mkdir()
        dest = staged / "ryan.pth"
        if source.suffix.lower() == ".zip":
            with zipfile.ZipFile(source) as z:
                files = [n for n in z.namelist() if not n.startswith("__MACOSX/")]
                model = select([n for n in files if n.lower().endswith(".pth")])
                indices = sorted(
                    (n for n in files if n.lower().endswith(".index")),
                    key=lambda n: "added" not in n.lower(),
                )
                for name, path in [
                    (model, dest),
                    (indices[0] if indices else None, staged / "ryan.index"),
                ]:
                    if name:
                        if z.getinfo(name).file_size > 1024**3:
                            raise ValueError("Profile member exceeds 1 GB.")
                        with z.open(name) as src, path.open("wb") as out:
                            shutil.copyfileobj(src, out)
        else:
            if source.suffix.lower() != ".pth":
                raise ValueError("Choose an Applio ZIP or exported .pth")
            shutil.copyfile(select([source]), dest)
        if index:
            if Path(index).suffix.lower() != ".index":
                raise ValueError("Choose a FAISS .index")
            shutil.copyfile(index, staged / "ryan.index")
        validate(dest)
        digest = hashlib.sha256()
        for path in sorted(staged.iterdir()):
            with path.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
        (staged / "validated").write_text(digest.hexdigest(), encoding="ascii")
        backup = Path(tmp) / "previous"
        if folder.exists():
            folder.rename(backup)
        try:
            staged.rename(folder)
        except OSError:
            if backup.exists():
                backup.rename(folder)
            raise


def pitch_shift(reference, base):
    if min(reference, base) <= 0 or not math.isfinite(reference + base):
        raise ValueError("Could not detect a speaking pitch.")
    return max(-12, min(12, round(12 * math.log2(reference / base))))


def median_pitch(audio):
    x = soxr.resample(audio[: 48000 * 8], 48000, 8000)
    values = []
    for i in range(0, len(x) - 400, 160):
        frame = x[i : i + 400]
        if np.sqrt(np.mean(frame**2)) < 0.008:
            continue
        y = frame - frame.mean()
        ac = np.correlate(y, y, "full")[399:]
        peaks = np.where((ac[1:-1] > ac[:-2]) & (ac[1:-1] >= ac[2:]))[0] + 1
        peaks = peaks[(peaks >= 20) & (peaks <= 120)]
        if len(peaks):
            lag = peaks[ac[peaks].argmax()]
            if ac[lag] > 0.4 * ac[0]:
                values.append(8000 / lag)
    return float(np.median(values)) if values else 0
