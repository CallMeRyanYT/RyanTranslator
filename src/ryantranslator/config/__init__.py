"""Validated, atomic per-user preferences. No transcript or audio is persisted."""

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


def data_dir() -> Path:
    return Path(os.environ.get("APPDATA", Path.home())) / "RyanTranslator"


@dataclass
class OverlayConfig:
    x: int | None = None
    y: int | None = None
    width: int = 900
    locked: bool = True
    font_size: int = 30
    text_color: str = "#FFFFFF"
    outline: int = 3
    opacity: int = 55
    max_lines: int = 2
    fade_seconds: float = 6
    show_original: bool = False
    show_dot: bool = False


@dataclass
class Config:
    mode: str = "system"
    device_index: int | None = None
    device_name: str = ""
    process_id: int | None = None
    process_name: str = ""
    preset: str = "large-v3-turbo"
    translator: str = "web"
    source: str = "ru"
    hide_english: bool = True
    direct: bool = False
    threshold: float = 0.5
    silence_ms: int = 450
    visible: bool = True
    overlay: OverlayConfig = field(default_factory=OverlayConfig)

    @property
    def use_direct(self) -> bool:
        return self.direct and self.preset == "medium"

    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        cfg = cls()
        try:
            raw = json.loads((path or data_dir() / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return cfg
        if isinstance(raw, dict):
            _restore(cfg, raw)
            if isinstance(raw.get("overlay"), dict):
                _restore(cfg.overlay, raw["overlay"])
        return cfg

    def save(self, path: Path | None = None) -> None:
        path = path or data_dir() / "config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(asdict(self), tmp, indent=2, ensure_ascii=False)
        try:
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)


_CHOICES = {
    "mode": {"system", "process"},
    "preset": {"large-v3-turbo", "small", "medium"},
    "translator": {"web", "offline"},
    "source": {"ru", "auto"},
}
_LIMITS = {
    "x": (-100000, 100000),
    "y": (-100000, 100000),
    "width": (300, 32000),
    "process_id": (1, 2**32 - 1),
    "device_index": (0, 65535),
    "font_size": (16, 64),
    "outline": (0, 8),
    "opacity": (0, 95),
    "max_lines": (1, 4),
    "fade_seconds": (1, 30),
    "threshold": (0.1, 0.9),
    "silence_ms": (200, 1500),
}


def _restore(obj, data: dict) -> None:
    for item in fields(obj):
        key = item.name
        value = data.get(key)
        if key in _LIMITS:
            low, high = _LIMITS[key]
            if type(value) not in (int, float) or not low <= value <= high:
                continue
            value = float(value) if key in ("threshold", "fade_seconds") else int(value)
        elif key in _CHOICES:
            if not isinstance(value, str) or value not in _CHOICES[key]:
                continue
        elif key == "text_color":
            if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
                continue
        elif type(value) is not type(getattr(obj, key)) or key == "overlay":
            continue
        setattr(obj, key, value)
