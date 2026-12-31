"""Pinned, resumable model downloads. Verify weights and GigaAM implementation before loading."""

import hashlib
import http.client
import json
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event

Progress = Callable[[str, int], None]

# Avoid hashing gigabytes again when Start follows the startup model check.
# Always revalidate after an app restart or a change to the file.
_verified: dict[Path, tuple[int, int, str]] = {}


@dataclass(frozen=True)
class Snapshot:
    repo: str
    revision: str
    files: dict[str, tuple[int, str]]  # size in bytes, SHA-256


_SHARED = {
    "tokenizer.json": (2203239, "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
    "vocabulary.txt": (459861, "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
}
SNAPSHOTS = {
    "small": Snapshot(
        "SYSTRAN/faster-whisper-small",
        "536b0662742c02347bc0e980a01041f333bce120",
        {
            **_SHARED,
            "config.json": (2370, "b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828"),
            "model.bin": (483546902, "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"),
        },
    ),
    "medium": Snapshot(
        "SYSTRAN/faster-whisper-medium",
        "08e178d48790749d25932bbc082711ddcfdfbc4f",
        {
            **_SHARED,
            "config.json": (2257, "3622a2ddc41ec0e0fd4e68c13c6830f03b90c38d89aaad184de02c8c642cf807"),
            "model.bin": (
                1527906378,
                "9b45e1009dcc4ab601eff815b61d80e60ce3fd8c74c1a14f4a282258286b51ae",
            ),
        },
    ),
    "large-v3-turbo": Snapshot(
        "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
        {
            "config.json": (2263, "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e"),
            "preprocessor_config.json": (
                340,
                "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
            ),
            "tokenizer.json": (
                2710337,
                "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd",
            ),
            "vocabulary.json": (
                1068114,
                "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
            ),
            "model.bin": (
                1617884929,
                "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da",
            ),
        },
    ),
    "opus-mt-ru-en": Snapshot(
        "Sams200/opus-mt-ru-en",
        "f636008a89a03d0805345ced4d2ae7bf319eb2f9",
        {
            "config.json": (223, "8f6496adfc930cbfecbe8281112197705c488fab47d34b4829b06d7f478909af"),
            "shared_vocabulary.json": (
                2300269,
                "bf1812383ed402163a2ed1b553e175e7db96a54ed68b6c15566018fdf945ed99",
            ),
            "source.spm": (1080169, "745998e51ba5b058e38b7ac7765c25c43ed5c1c39cc92b27163b9b2e323c9d7c"),
            "target.spm": (802781, "16bebef1389a0b8ab452772c4e35b9e605e5713f8ac7baa71ca701394eaa086d"),
            "model.bin": (305898779, "e5e19805236fa088a3635246b62c8fef00c44131078970d457793c2d2b035f67"),
        },
    ),
}


MANIFEST = Path(__file__).resolve().parents[1] / "config" / "model_manifest.json"
for _name, _data in json.loads(MANIFEST.read_text(encoding="utf8")).items():
    SNAPSHOTS[_name] = Snapshot(**_data)


def check_cancelled(stop: Event) -> None:
    if stop.is_set():
        raise InterruptedError("Model preparation stopped")


def _digest(path: Path, stop: Event) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            check_cancelled(stop)
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(url: str, part: Path, size: int, update: Callable[[int], None], stop: Event) -> None:
    offset = part.stat().st_size if part.is_file() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "RyanTranslator"})
    if 0 < offset < size:
        request.add_header("Range", f"bytes={offset}-")
    with urllib.request.urlopen(request, timeout=8) as response:
        if response.status == 206:
            if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                part.unlink(missing_ok=True)
                raise OSError("Invalid download range")
        else:
            offset = 0
        with part.open("ab" if offset else "wb") as stream:
            while chunk := response.read(128 * 1024):
                check_cancelled(stop)
                offset += len(chunk)
                if offset > size:
                    raise OSError("Model file exceeds expected size")
                stream.write(chunk)
                update(offset)
    if offset != size:
        raise OSError("Incomplete download")


def _ensure_file(snapshot: Snapshot, path: Path, update: Callable[[int], None], stop: Event) -> None:
    nested = "/".join(path.parts[-2:])
    name = nested if nested in snapshot.files else path.name
    size, expected = snapshot.files[name]
    if path.is_file():
        stat = path.stat()
        key = (stat.st_mtime_ns, stat.st_ino, expected)
        if stat.st_size == size and (_verified.get(path) == key or _digest(path, stop) == expected):
            _verified[path] = key
            return
    part = path.with_suffix(path.suffix + ".part")
    url = f"https://huggingface.co/{snapshot.repo}/resolve/{snapshot.revision}/{name}"
    for attempt in range(3):
        check_cancelled(stop)
        try:
            if not part.is_file() or part.stat().st_size != size:
                _fetch(url, part, size, update, stop)
            if _digest(part, stop) != expected:
                part.unlink()
                raise OSError("SHA-256 mismatch")
            part.replace(path)
            stat = path.stat()
            _verified[path] = (stat.st_mtime_ns, stat.st_ino, expected)
            return
        except (OSError, http.client.HTTPException) as exc:
            check_cancelled(stop)
            if attempt == 2 or isinstance(exc, PermissionError):
                raise RuntimeError(f"Could not install {snapshot.repo}/{path.name}: {exc}") from exc
            stop.wait(0.5 * (attempt + 1))


def prepare_models(root: Path, preset: str, direct: bool, progress: Progress, stop: Event) -> None:
    """Prepare the offline fallback before starting capture, even in web mode."""
    names = [preset] if direct else [preset, "opus-mt-ru-en"]
    total = sum(size for name in names for size, _ in SNAPSHOTS[name].files.values())
    completed = 0
    last = -1

    def report(offset: int) -> None:
        nonlocal last
        percent = (completed + offset) * 95 // total
        if percent != last:
            progress(f"Downloading {name}", percent)
            last = percent

    for name in names:
        check_cancelled(stop)
        snapshot = SNAPSHOTS[name]
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        progress(f"Checking {name}", completed * 95 // total)
        for filename, (size, _) in snapshot.files.items():
            check_cancelled(stop)
            (folder / filename).parent.mkdir(exist_ok=True, parents=True)
            _ensure_file(snapshot, folder / filename, report, stop)
            completed += size
    check_cancelled(stop)
    progress("Models verified", 95)
