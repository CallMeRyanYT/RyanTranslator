"""Validated, atomic per-user preferences. No transcript or audio is persisted."""

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from ryantranslator.audio.devices import (
    DEFAULT_HOST_API,
    DeviceSpec,
    is_virtual_playback_endpoint,
)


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
    fade_seconds: float = 7
    show_original: bool = False
    show_dot: bool = False
    live_drafts: bool = False


@dataclass
class Config:
    mode: str = "system"
    output_device: DeviceSpec = field(
        default_factory=lambda: DeviceSpec("", DEFAULT_HOST_API, "loopback")
    )
    process_id: int | None = None
    process_name: str = ""
    preset: str = "large-v3-turbo"
    translator: str = "web"
    master_key: str = "F9"
    show_pill: bool = False
    pill_x: int | None = None
    pill_y: int | None = None
    unload_on_pause: bool = False
    web_fallback: bool = False
    auto_check_updates: bool = True
    settings_version: int = 5
    endpoint: str = "http://127.0.0.1:11434/v1"
    endpoint_model: str = "qwen3:4b"
    ptt_key: str = "Right Alt"
    mic_device: DeviceSpec = field(
        default_factory=lambda: DeviceSpec("", DEFAULT_HOST_API, "input")
    )
    cable_device: DeviceSpec = field(
        default_factory=lambda: DeviceSpec("", DEFAULT_HOST_API, "output")
    )
    mic_enabled: bool = False
    sidetone: int = 0
    normalize_voice: bool = True
    mute_processing: bool = True
    offload_tts: bool = True
    voice: str = "dmitry"
    voice_speed: int = 10
    source: str = "ru"
    strictness: str = "strict"
    hide_english: bool = True
    threshold: float = 0.5
    silence_ms: int = 325
    visible: bool = True
    overlay: OverlayConfig = field(default_factory=OverlayConfig)

    @property
    def device_name(self) -> str:
        return self.output_device.device_name

    @device_name.setter
    def device_name(self, value: str) -> None:
        self.output_device.device_name = value

    @property
    def mic_name(self) -> str:
        return self.mic_device.device_name

    @mic_name.setter
    def mic_name(self, value: str) -> None:
        self.mic_device.device_name = value

    @property
    def cable_name(self) -> str:
        return self.cable_device.device_name

    @cable_name.setter
    def cable_name(self, value: str) -> None:
        self.cable_device.device_name = value

    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        cfg = cls()
        try:
            raw = json.loads((path or data_dir() / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return cfg
        if isinstance(raw, dict):
            raw = dict(raw)
            version = raw.get("settings_version", 1)
            migrated_from = version if isinstance(version, int) else 1
            if migrated_from < 4:
                # Upgrade older defaults to the ultra-low-latency, smooth-subtitle stack
                # while respecting explicit custom/offline choices.
                if raw.get("preset") == "large-v3-russian":
                    raw.pop("preset", None)
                if raw.get("translator") == "local":
                    raw.pop("translator", None)
                if raw.get("voice") == "clone":
                    raw.pop("voice", None)
                if raw.get("silence_ms") == 450:
                    raw.pop("silence_ms", None)
                if isinstance(raw.get("overlay"), dict):
                    overlay = dict(raw["overlay"])
                    if overlay.get("max_lines") == 4:
                        overlay.pop("max_lines", None)
                    if "settings_version" not in raw and overlay.get("fade_seconds") == 6:
                        overlay.pop("fade_seconds", None)
                    raw["overlay"] = overlay
            if migrated_from < 5:
                raw["settings_version"] = 5
            _restore(cfg, raw)
            if isinstance(raw.get("overlay"), dict):
                _restore(cfg.overlay, raw["overlay"])
            for field_name, legacy_key, direction in _DEVICE_FIELDS:
                spec = getattr(cfg, field_name)
                if isinstance(raw.get(field_name), dict):
                    _restore_device(spec, raw[field_name], direction)
                elif isinstance(raw.get(legacy_key), str):
                    spec.device_name = raw[legacy_key]
            if migrated_from < 5 and is_virtual_playback_endpoint(cfg.output_device.device_name):
                # Recover configs accidentally scroll-wheeled onto dead virtual loopbacks
                # (e.g., Steam Streaming Microphone / VB-Cable) before wheel guards existed.
                cfg.output_device.device_name = ""
        return cfg

    def save(self, path: Path | None = None) -> None:
        path = path or data_dir() / "config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        payload.pop("device_index", None)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(payload, tmp, indent=2, ensure_ascii=False)
        try:
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)


_DEVICE_FIELDS = (
    ("output_device", "device_name", "loopback"),
    ("mic_device", "mic_name", "input"),
    ("cable_device", "cable_name", "output"),
)
_NESTED_KEYS = {"overlay", "output_device", "mic_device", "cable_device"}
_DIRECTIONS = {"loopback", "input", "output"}

_CHOICES = {
    "mode": {"system", "process"},
    "preset": {"large-v3-turbo", "large-v3", "large-v3-russian"},
    "translator": {"local", "web", "offline", "endpoint"},
    "voice": {"clone", "dmitry", "svetlana", "silero"},
    "source": {"ru", "auto"},
    "strictness": {"strict", "mixed"},
}
_LIMITS = {
    "x": (-100000, 100000),
    "y": (-100000, 100000),
    "width": (300, 32000),
    "sidetone": (0, 70),
    "voice_speed": (-20, 40),
    "pill_x": (-100000, 100000),
    "pill_y": (-100000, 100000),
    "process_id": (1, 2**32 - 1),
    "font_size": (16, 64),
    "outline": (0, 8),
    "opacity": (0, 95),
    "max_lines": (1, 4),
    "fade_seconds": (1, 30),
    "threshold": (0.1, 0.9),
    "silence_ms": (200, 1500),
}


def _restore_device(spec: DeviceSpec, data: dict, default_direction: str) -> None:
    name = data.get("device_name")
    if isinstance(name, str):
        spec.device_name = name
    host_api = data.get("host_api_name")
    if isinstance(host_api, str) and host_api.strip():
        spec.host_api_name = host_api.strip()
    direction = data.get("direction")
    if isinstance(direction, str) and direction in _DIRECTIONS:
        spec.direction = direction
    else:
        spec.direction = default_direction


def _restore(obj, data: dict) -> None:
    for item in fields(obj):
        key = item.name
        if key in _NESTED_KEYS:
            continue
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
        elif type(value) is not type(getattr(obj, key)):
            continue
        setattr(obj, key, value)
