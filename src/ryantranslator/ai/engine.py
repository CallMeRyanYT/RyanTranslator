"""One worker owns the recognizer, translator and any live CUDA allocations."""

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import perf_counter
from typing import TYPE_CHECKING

from .device import detect_device
from .models import Progress, check_cancelled, prepare_models
from .translation import OpusTranslator, Translator

if TYPE_CHECKING:
    import numpy as np

_log = logging.getLogger(__name__)
_FILLER = (
    "thank you for watching",
    "thanks for watching",
    "subtitles by",
    "продолжение следует",
    "субтитры",
    "редактор субтитров",
    "спасибо за просмотр",
)


def is_junk(text: str, no_speech_prob: float = 0, compression_ratio: float = 0) -> bool:
    if no_speech_prob > 0.65 or compression_ratio > 2.4:
        return True
    words = re.findall(r"[^\W_]+", text.casefold())
    normalized = " ".join(words)
    if not words or any(normalized == s or normalized.startswith(s + " ") for s in _FILLER):
        return True
    # Catch loops with differing punctuation and one- to four-word periods.
    if any(len(words) >= 3 * n and words[n:] == words[:-n] for n in range(1, 5)):
        return True
    return any(words[i : i + 4] == [word] * 4 for i, word in enumerate(words))


@dataclass(frozen=True, slots=True)
class Result:
    english: str
    original: str
    language: str
    stt_ms: int
    tr_ms: int
    offline: bool


def _load(path: Path, device: str):
    from faster_whisper import WhisperModel

    cpu = device == "CPU"
    return WhisperModel(
        str(path),
        device="cpu" if cpu else "cuda",
        compute_type="int8" if cpu else "int8_float16",
        cpu_threads=min(6, max(2, (os.cpu_count() or 8) // 2)),
        num_workers=1,
        local_files_only=True,
    )


class Engine:
    def __init__(
        self,
        models_dir: Path,
        preset: str,
        translator: str,
        source: str,
        hide_english: bool,
        direct: bool,
        progress: Progress,
        stop: Event,
    ):
        self.stop = stop
        self.source = None if source == "auto" else "ru"
        self.hide_english = hide_english and source == "auto"
        # Guard the actual inference call even if a stale config enables it.
        self.direct = direct and preset == "medium"
        self.path = models_dir / preset
        self.translator = None
        prepare_models(models_dir, preset, self.direct, progress, stop)
        progress("Detecting acceleration", 96)
        self.device = detect_device()
        if not self.direct:
            progress("Loading local translator", 97)
            local = OpusTranslator(models_dir / "opus-mt-ru-en")
            self.translator = Translator(local, translator == "web", stop)
        check_cancelled(stop)
        progress(f"Loading {preset} on {self.device}", 98)
        try:
            self.model = _load(self.path, self.device)
        except (RuntimeError, ValueError, OSError, MemoryError) as exc:
            if self.device == "CPU":
                raise
            self._fallback(exc)
        progress(f"Ready on {self.device}", 100)

    def _fallback(self, exc: Exception) -> None:
        _log.warning("Switching to CPU int8 after GPU error: %s", exc)
        check_cancelled(self.stop)
        self.model = None
        self.device = "CPU"
        self.model = _load(self.path, self.device)

    def _decode(self, audio, final: bool, task: str) -> tuple[str, str]:
        segments, info = self.model.transcribe(
            audio,
            language=self.source,
            task=task,
            beam_size=3 if final else 1,
            temperature=0.0,
            condition_on_previous_text=False,
            no_repeat_ngram_size=4,
            vad_filter=False,  # already segmented upstream
            without_timestamps=True,
            no_speech_threshold=0.65,
            max_new_tokens=128,
        )
        if self.hide_english and info.language == "en":
            return "", info.language
        parts = [
            segment.text.strip()
            for segment in segments
            if not is_junk(segment.text, segment.no_speech_prob, segment.compression_ratio)
        ]
        return " ".join(parts), info.language

    def _transcribe(self, audio, final: bool, task: str) -> tuple[str, str]:
        check_cancelled(self.stop)
        try:
            return self._decode(audio, final, task)
        except (RuntimeError, ValueError, OSError, MemoryError) as exc:
            # CUDA may initialize successfully yet fail on its first kernel,
            # or a game may exhaust VRAM after several successful captions.
            if self.device == "CPU":
                raise
            self._fallback(exc)
        return self._decode(audio, final, task)

    def recognize(self, audio: "np.ndarray", final: bool) -> Result | None:
        start = perf_counter()
        text, language = self._transcribe(audio, final, "translate" if self.direct else "transcribe")
        check_cancelled(self.stop)
        if not text or is_junk(text):
            return None
        decoded = perf_counter()
        if self.direct:
            english, offline = text, True
            # Direct Whisper emits English alone. Keep the source for history
            # without doubling the work on every interim update.
            original = self._transcribe(audio, True, "transcribe")[0] if final else ""
        else:
            original = text
            english, offline = self.translator.translate(text, language, final)
        check_cancelled(self.stop)
        if not english or is_junk(english):
            return None
        return Result(
            english,
            original,
            language,
            round((decoded - start) * 1000),
            round((perf_counter() - decoded) * 1000),
            offline,
        )

    def close(self) -> None:
        # Release the pybind objects on their owning thread, including when
        # the worker exits after an exception and is retained by the UI.
        self.model = None
        self.translator = None
