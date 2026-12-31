"""Speech recognition shared by desktop loopback and push-to-translate."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import perf_counter

from . import memory
from .device import detect_device
from .models import check_cancelled
from .stream_stt import Word

_log = logging.getLogger(__name__)

HOTWORDS = "пушим, мид, лоу, хп, раш, агро, лут, кемпер, флешка, катка, бот, хил, снайпер, спавн, афк, имба, тиммейт, клатч, деф, ульта"
PRIMER = "Привет, ребят, разговариваем в голосовом чате, обсуждаем игру и шутим."
CLUSTER = ("ru", "uk", "be", "kk", "bg", "sr", "az", "hy", "ka", "uz", "ky", "tg")
_FILLER = (
    "thank you for watching",
    "thanks for watching",
    "subtitles by",
    "продолжение следует",
    "субтитры",
    "редактор субтитров",
    "спасибо за просмотр",
)
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_NORM_RE = re.compile(r"[^\w\s]+")


@dataclass(frozen=True)
class DecodeMetrics:
    """Per-utterance timing and 3-layer Russian-Only Gate telemetry."""

    lang_gate_ms: int = 0
    stt_ms: int = 0
    detected_lang: str = ""
    p_ru: float = 0.0
    p_en: float = 0.0
    cis: float = 0.0
    cyrillic_ratio: float = 0.0
    rejected_reason: str = ""


def script_counts(text: str) -> tuple[int, int]:
    """Return `(cyrillic_letter_count, latin_letter_count)`."""
    return len(_CYRILLIC_RE.findall(text)), len(_LATIN_RE.findall(text))


def probabilities(lang, prob, all_probs):
    probs = dict(all_probs or ())
    probs.setdefault(lang, prob)
    ru = float(probs.get("ru", 0))
    cis = sum(float(probs.get(code, 0)) for code in CLUSTER[1:])
    return ru, cis, float(probs.get("en", 0))


def check_language_gate(detected_lang, lang_prob, all_probs=None):
    ru, cis, en = probabilities(detected_lang, lang_prob, all_probs)
    rejected = en >= 0.65 or (en >= 0.42 and en > 1.4 * (ru + cis))
    return not rejected, ru, en, "confident English" if rejected else ""


def check_cyrillic_ratio(text):
    cyr, lat = script_counts(text)
    ratio = cyr / max(1, cyr + lat)
    passed = not (ratio < 0.45 and cyr < 2)
    return passed, ratio, "" if passed else "Latin output"


def normalized_levenshtein_similarity(left: str, right: str) -> float:
    """Return normalized Levenshtein similarity in [0.0, 1.0]."""
    a = " ".join(_NORM_RE.sub(" ", left.casefold()).split())
    b = " ".join(_NORM_RE.sub(" ", right.casefold()).split())
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, 1):
        curr = [i]
        for j, ch_b in enumerate(b, 1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return 1.0 - (prev[-1] / max(len(a), len(b)))


def is_english_echo(original: str, translated: str) -> bool:
    """Layer 3 safety check: reject already-English text echoing unchanged onto the overlay."""
    cyr, lat = script_counts(original)
    mostly_latin = lat > 0 and (cyr < 2 or lat >= cyr)
    if not mostly_latin:
        return False
    return normalized_levenshtein_similarity(original, translated) > 0.85


def russian_speech(text: str) -> str:
    """Keep Russian clauses, including names like Discord, but drop English-only turns."""
    kept = []
    for sentence in re.split(r"(?<=[.!?…])\s+|\n+", text):
        russian, latin = script_counts(sentence)
        if russian and russian * 2 >= latin:
            kept.append(sentence.strip())
    return " ".join(kept)


def is_junk(text: str, no_speech_prob: float = 0, compression_ratio: float = 0) -> bool:
    if no_speech_prob > 0.65 or compression_ratio > 2.2:
        return True
    words = re.findall(r"[^\W_]+", text.casefold())
    normalized = " ".join(words)
    if not words or any(normalized == s or normalized.startswith(s + " ") for s in _FILLER):
        return True
    # Catch loops with differing punctuation and one- to four-word periods.
    if any(len(words) >= 3 * n and words[n:] == words[:-n] for n in range(1, 5)):
        return True
    return any(words[i : i + 4] == [word] * 4 for i, word in enumerate(words))


def _load(path: Path, device: str):
    from faster_whisper import WhisperModel
    from faster_whisper.audio import pad_or_trim

    class LiveWhisper(WhisperModel):
        """Reuse one encoder pass for pre-transcription language detection and decoding."""

        _encoded = None

        def clear_encoded(self) -> None:
            self._encoded = None

        def detect_language(self, audio=None, features=None, **kwargs):
            self._encoded = None
            if features is None and audio is not None:
                if len(audio) > self.feature_extractor.n_samples:
                    return super().detect_language(audio=audio, features=None, **kwargs)
                features = self.feature_extractor(audio)
            if features is None or features.shape[-1] > self.feature_extractor.nb_max_frames:
                return super().detect_language(audio=audio, features=features, **kwargs)
            # Match faster-whisper's decoding window exactly (drops the extra padding frame).
            trimmed = features[..., :-1] if features.shape[-1] > 1 else features
            self._encoded = self.encode(pad_or_trim(trimmed))
            ranking = self.model.detect_language(self._encoded)[0]
            probabilities = [(token[2:-2], probability) for token, probability in ranking]
            return *probabilities[0], probabilities

        def generate_segments(self, features, tokenizer, options, log_progress, encoder_output=None):
            # transcribe creates this iterator synchronously, even for rejected languages.
            first, self._encoded = self._encoded, None
            return super().generate_segments(
                features,
                tokenizer,
                options,
                log_progress,
                encoder_output=first if first is not None else encoder_output,
            )

    cpu = device == "CPU"
    return LiveWhisper(
        str(path),
        device="cpu" if cpu else "cuda",
        compute_type="int8" if cpu else memory.speech_precision(memory.free_mib(), path.name),
        cpu_threads=min(6, max(2, (os.cpu_count() or 8) // 2)),
        num_workers=1,
        local_files_only=True,
    )


class Speech:
    def __init__(self, path, progress, stop):
        self.lock = RLock()
        self.language_check = None
        self.reset()
        self.path = path
        with memory.allocation:
            self.device = detect_device()
            progress(f"Loading {path.name} on {self.device}", 98)
            check_cancelled(stop)
            try:
                self.model = _load(path, self.device)
            except (OSError, RuntimeError, ValueError, MemoryError):
                if self.device == "CPU":
                    raise
                self._fallback()

    def enable_language_check(self, path):
        from faster_whisper import WhisperModel

        try:
            self.language_check = WhisperModel(
                str(path), device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True
            )
        except (OSError, RuntimeError, ValueError, MemoryError):
            _log.warning("Independent language check unavailable")

    def _fallback(self):
        self.model = None
        self.device = "CPU"
        self.model = _load(self.path, "CPU")
        self.reset()

    def reset(self):
        self._detection = None
        self.words = ()
        self.last_metrics = DecodeMetrics()

    def warm(self, stop):
        import numpy as np

        with self.lock:
            self.decode(np.zeros(8000, np.float32), stop, all_russian=True)
            self.reset()

    def decode(
        self,
        audio,
        stop,
        *,
        final=True,
        all_russian=False,
        mic=False,
        reference=False,
        stream_id=None,
        clock=None,
    ):
        with self.lock, memory.allocation:
            check_cancelled(stop)
            args = (audio, stop, all_russian, mic, reference, stream_id, clock)
            try:
                return self._decode(*args)
            except (RuntimeError, ValueError, MemoryError, OSError) as exc:
                check_cancelled(stop)
                if self.device == "CPU":
                    raise
                _log.warning("Falling back to CPU: %s", type(exc).__name__)
                self._fallback()
                return self._decode(*args)

    def _decode(self, audio, stop, all_russian, mic, reference, stream_id, clock):
        start = perf_counter()
        self.words = ()
        voice = mic or reference
        lang = "en" if mic else "ru"
        detected = lang
        ru = cis = en = ratio = gate_ms = 0.0

        def finish(text, reason=""):
            self.last_metrics = DecodeMetrics(
                lang_gate_ms=round(gate_ms),
                stt_ms=round((perf_counter() - start) * 1000),
                detected_lang=detected,
                p_ru=ru,
                cis=cis,
                p_en=en,
                cyrillic_ratio=ratio,
                rejected_reason=reason,
            )
            return text, lang

        detect = not (voice or all_russian)
        detector = self.language_check or self.model
        if detect and hasattr(detector, "detect_language"):
            now = start if clock is None else clock
            cached = self._detection
            if (
                stream_id is not None
                and cached
                and cached[0] == stream_id
                and 0 <= now - cached[1] < 1.5
            ):
                evidence = cached[2]
            else:
                try:
                    evidence = detector.detect_language(audio)
                except (RuntimeError, ValueError, MemoryError, OSError):
                    if self.language_check is None:
                        raise
                    self.language_check = None
                    evidence = self.model.detect_language(audio)
                self._detection = (stream_id, now, evidence)
            detected, prob, ranking = evidence
            ru, cis, en = probabilities(detected, prob, ranking)
            gate_ms = (perf_counter() - start) * 1000
            if not check_language_gate(*evidence)[0]:
                if hasattr(self.model, "clear_encoded"):
                    self.model.clear_encoded()
                return finish("", "English")
        check_cancelled(stop)
        segments, info = self.model.transcribe(
            audio,
            task="transcribe",
            language=lang,
            beam_size=1 if voice else 3,
            best_of=1 if voice else 3,
            patience=1.0,
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=None if voice else PRIMER,
            hotwords=None if voice else HOTWORDS,
            vad_filter=False,
            no_repeat_ngram_size=4,
            without_timestamps=voice,
            word_timestamps=not voice,
            no_speech_threshold=0.65,
            compression_ratio_threshold=2.2,
            log_prob_threshold=-1.1,
            max_new_tokens=200 if voice else 120,
        )
        if detect and not hasattr(detector, "detect_language"):
            detected = info.language
            evidence = (
                detected,
                getattr(info, "language_probability", 0.0),
                getattr(info, "all_language_probs", None),
            )
            ru, cis, en = probabilities(*evidence)
            if not check_language_gate(*evidence)[0]:
                return finish("", "English")
        parts = []
        words = []
        for seg in segments:
            check_cancelled(stop)
            if is_junk(seg.text, seg.no_speech_prob, seg.compression_ratio):
                continue
            parts.append(seg.text.strip())
            for w in getattr(seg, "words", None) or ():
                words.append(Word(w.word, w.start, w.end))
        text = " ".join(parts)
        if is_junk(text) or not voice and len(text) > 20 and (text in PRIMER or text in HOTWORDS):
            return finish("", "Silence / junk")
        if not voice:
            passed, ratio, reason = check_cyrillic_ratio(text)
            if not passed:
                return finish("", reason)
        self.words = tuple(words)
        return finish(text)
