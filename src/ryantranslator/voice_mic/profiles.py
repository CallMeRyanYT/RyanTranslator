"""Validate exports before replacing the user's active profile."""

import hashlib
import json
import math
import re
import shutil
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import soxr

META_FILE = "meta.json"


def select(names):
    usable = [n for n in names if not re.match(r"^[gd]_", Path(n).name, re.I)]
    if len(usable) != 1:
        raise ValueError(
            "Select one exported Applio inference .pth. G_ and D_ files are training checkpoints."
        )
    return usable[0]


def read_meta(folder: Path) -> dict[str, str]:
    """Return metadata for the installed RVC profile, or {} when no profile exists."""
    folder = Path(folder)
    if not (folder / "ryan.pth").is_file():
        return {}
    meta: dict[str, str] = {}
    meta_path = folder / META_FILE
    if meta_path.is_file():
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key in ("model_name", "index_name", "source_name", "source_dir", "imported_at"):
                    val = raw.get(key)
                    if isinstance(val, str) and val.strip():
                        meta[key] = val.strip()
        except (OSError, ValueError):
            pass
    if not meta.get("model_name"):
        meta["model_name"] = "ryan.pth"
    if (folder / "ryan.index").is_file():
        meta.setdefault("index_name", "ryan.index")
    else:
        meta["index_name"] = ""
    return meta


def install(source, index, folder, validate):
    source = Path(source)
    folder = Path(folder)
    folder.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        staged = Path(tmp) / "profile"
        staged.mkdir()
        dest = staged / "ryan.pth"
        model_name = ""
        index_name = ""
        if source.suffix.lower() == ".zip":
            with zipfile.ZipFile(source) as z:
                files = [n for n in z.namelist() if not n.startswith("__MACOSX/")]
                model = select([n for n in files if n.lower().endswith(".pth")])
                model_name = Path(model).name
                indices = sorted(
                    (n for n in files if n.lower().endswith(".index")),
                    key=lambda n: "added" not in n.lower(),
                )
                picked_index = indices[0] if indices else None
                if picked_index:
                    index_name = Path(picked_index).name
                for name, path in [
                    (model, dest),
                    (picked_index, staged / "ryan.index"),
                ]:
                    if name:
                        if z.getinfo(name).file_size > 1024**3:
                            raise ValueError("Profile member exceeds 1 GB.")
                        with z.open(name) as src, path.open("wb") as out:
                            shutil.copyfileobj(src, out)
        else:
            if source.suffix.lower() != ".pth":
                raise ValueError("Choose an Applio ZIP or exported .pth")
            picked_model = Path(select([source]))
            model_name = picked_model.name
            shutil.copyfile(picked_model, dest)
        if index:
            index_path = Path(index)
            if index_path.suffix.lower() != ".index":
                raise ValueError("Choose a FAISS .index")
            index_name = index_path.name
            shutil.copyfile(index_path, staged / "ryan.index")
        validate(dest)
        meta = {
            "model_name": model_name or "ryan.pth",
            "index_name": index_name,
            "source_name": source.name,
            "source_dir": str(source.parent),
            "imported_at": datetime.now().isoformat(timespec="seconds"),
        }
        (staged / META_FILE).write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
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
        return meta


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
