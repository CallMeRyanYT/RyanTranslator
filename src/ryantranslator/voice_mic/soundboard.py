"""Render outside the audio callback. Only a RAM lookup is needed during playback."""

import hashlib
import json
from threading import Lock

from ryantranslator.ai.models import check_cancelled
from ryantranslator.config import data_dir

from .dataset import save
from .tts import read_audio

SETTINGS = (
    "voice",
    "voice_mode",
    "delivery",
    "voice_speed",
    "pitch_shift",
    "protect",
    "index_rate",
    "filter_radius",
    "rms_mix_rate",
    "normalize_voice",
    "phrases",
)


class Board:
    def __init__(self, folder=None):
        self.folder = folder or data_dir() / "soundboard_cache"
        self.lock = Lock()
        self.slots = {}

    def render(self, cfg, voices, names, stop, progress, *, force=False, restore=False):
        with self.lock:
            check_cancelled(stop)
            marker = voices.folder / "validated"
            profile = marker.read_text() if cfg.voice_mode == "ryan_rvc" and marker.exists() else ""
            key = [getattr(cfg, k) for k in SETTINGS] + [profile, names.words]
            signature = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
            rendered = {}
            for i, (_, phrase) in enumerate(cfg.phrases):
                check_cancelled(stop)
                path = self.folder / f"{i + 1}.wav"
                stamp = path.with_suffix(".sha256")
                audio = None
                if not force and path.exists() and stamp.exists() and stamp.read_text() == signature:
                    try:
                        audio = read_audio(path)
                    except Exception:
                        pass
                if audio is None:
                    if restore:
                        continue
                    progress(f"Rendering phrase {i + 1} / 6", i * 100 // 6)
                    audio = voices.synthesize(names.replace(phrase), cfg, progress, stop)
                    check_cancelled(stop)
                    if profile and voices.hint:
                        raise RuntimeError(voices.hint)
                    stamp.unlink(missing_ok=True)
                    save(path, audio)
                    stamp.write_text(signature)
                check_cancelled(stop)
                rendered[i] = audio
            check_cancelled(stop)
            self.slots = rendered
            return len(rendered)
