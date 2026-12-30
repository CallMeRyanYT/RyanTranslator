"""Speech recognition shared by desktop loopback and push-to-translate."""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import perf_counter

from . import memory
from .device import detect_device
from .models import check_cancelled

_log = logging.getLogger(__name__)
HOTWORDS = (
    "чел, бро, рофл, кринж, имба, база, жиза, душнила, скуф, альтушка, пикми, "
    "чиназес, обоюдно, сигма, тильт, забей, жесть, треш, хз, пон, норм, вайб, кайф, "
    "пушить, лутать, кемпить, тащить, заруинить, слить, агриться, блять, сука, "
    "пиздец, ебать, нахуй, ахуеть, похуй"
)
PRIMER = "Разговор в Дискорде. Слева двое, прикрой! Чекни мид, я на лоу хп. Ща, бро, всё норм."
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
    cyrillic_ratio: float = 0.0
    rejected_reason: str = ""


def script_counts(text: str) -> tuple[int, int]:
    """Return `(cyrillic_letter_count, latin_letter_count)`."""
    return len(_CYRILLIC_RE.findall(text)), len(_LATIN_RE.findall(text))


def check_language_gate(
    detected_lang: str,
    lang_prob: float,
    all_probs=None,
    *,
    strictness: str = "strict",
) -> tuple[bool, float, float, str]:
    """Layer 1 pre-transcription Russian-Only language gate.

    Strict Russian-Only defaults:
      Hard-reject if detected_lang == 'en' OR p_en >= 0.25 OR p_ru < 0.65 OR p_ru < p_en * 2.5.
    """
    probs = dict(all_probs or ())
    p_ru = float(probs.get("ru", lang_prob if detected_lang == "ru" else 0.0))
    p_en = float(probs.get("en", lang_prob if detected_lang == "en" else 0.0))

    if strictness == "mixed":
        max_en, min_ru, min_ratio = 0.45, 0.45, 1.5
    else:
        max_en, min_ru, min_ratio = 0.25, 0.65, 2.5

    if detected_lang == "en":
        return False, p_ru, p_en, "detected_en"
    if p_en >= max_en:
        return False, p_ru, p_en, f"p_en={p_en:.2f}>={max_en:.2f}"
    if p_ru < min_ru:
        return False, p_ru, p_en, f"p_ru={p_ru:.2f}<{min_ru:.2f}"
    if p_ru < p_en * min_ratio:
        return False, p_ru, p_en, f"p_ru={p_ru:.2f}<{min_ratio:.1f}*p_en({p_en:.2f})"
    return True, p_ru, p_en, ""


def check_cyrillic_ratio(text: str, *, strictness: str = "strict") -> tuple[bool, float, str]:
    """Layer 2 post-STT Cyrillic script ratio gate.

    Strict default: reject if cyrillic < 2 or cyrillic / (cyrillic + latin) < 0.65.
    """
    cyr, lat = script_counts(text)
    total = cyr + lat
    if cyr < 2 or total == 0:
        return False, 0.0, f"cyrillic={cyr}<2"
    ratio = cyr / total
    min_ratio = 0.40 if strictness == "mixed" else 0.65
    if ratio < min_ratio:
        return False, ratio, f"cyrillic_ratio={ratio:.2f}<{min_ratio:.2f}"
    return True, ratio, ""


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
    if no_speech_prob > 0.6 or compression_ratio > 2.2:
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
        self.previous = ""
        self.last_speech = 0.0
        self.last_metrics = DecodeMetrics()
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

    def _english_interjection(self, audio):
        if self.language_check is not None:
            try:
                language, confidence, _ = self.language_check.detect_language(audio)
                return language == "en" and confidence >= 0.45
            except (RuntimeError, ValueError, MemoryError, OSError):
                self.language_check = None
        return False

    def _fallback(self):
        self.model = None
        self.device = "CPU"
        self.model = _load(self.path, "CPU")

    def reset(self):
        self.previous = ""
        self.last_speech = 0.0

    def decode(
        self,
        audio,
        stop,
        *,
        final=True,
        russian_only=True,
        hide_english=True,
        strictness="strict",
        mic=False,
        reference=False,
    ):
        with self.lock:
            check_cancelled(stop)
            now = time.monotonic()
            if now - self.last_speech > 8:
                self.reset()
            prime = not (mic or reference) and russian_only
            base_options = dict(
                task="transcribe",
                beam_size=1,
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False,
                initial_prompt=(PRIMER + " " + self.previous).strip() if prime else None,
                hotwords=HOTWORDS if prime else None,
                vad_filter=False,
                no_repeat_ngram_size=4,
                without_timestamps=True,
                no_speech_threshold=0.6,
                compression_ratio_threshold=2.2,
                max_new_tokens=200 if (mic or reference) else 120,
            )

            def run():
                lang_gate_ms = 0
                p_ru = 0.0
                p_en = 0.0
                t_start = perf_counter()

                # Layer 1: Pre-transcription language gate (never hardcode language="ru" before detection).
                detected_lang = "en" if mic else None
                use_pre_detect = (
                    not (mic or reference)
                    and (russian_only or hide_english)
                    and hasattr(self.model, "detect_language")
                )
                if use_pre_detect:
                    t_gate = perf_counter()
                    lang, prob, all_probs = self.model.detect_language(audio)
                    lang_gate_ms = round((perf_counter() - t_gate) * 1000)
                    probs = dict(all_probs or ())
                    p_ru = float(probs.get("ru", prob if lang == "ru" else 0.0))
                    p_en = float(probs.get("en", prob if lang == "en" else 0.0))

                    if russian_only:
                        passed, p_ru, p_en, reason = check_language_gate(
                            lang, prob, all_probs, strictness=strictness
                        )
                        if not passed:
                            if hasattr(self.model, "clear_encoded"):
                                self.model.clear_encoded()
                            self.last_metrics = DecodeMetrics(
                                lang_gate_ms=lang_gate_ms,
                                stt_ms=round((perf_counter() - t_start) * 1000),
                                detected_lang=lang,
                                p_ru=p_ru,
                                p_en=p_en,
                                rejected_reason=f"layer1:{reason}",
                            )
                            _log.info(
                                "[timing] Subtitle dropped by LangGate (%s): lang=%s p_ru=%.2f p_en=%.2f LangGate=%dms",
                                reason,
                                lang,
                                p_ru,
                                p_en,
                                lang_gate_ms,
                            )
                            return "", lang
                        if self._english_interjection(audio):
                            if hasattr(self.model, "clear_encoded"):
                                self.model.clear_encoded()
                            self.last_metrics = DecodeMetrics(
                                lang_gate_ms=lang_gate_ms,
                                stt_ms=round((perf_counter() - t_start) * 1000),
                                detected_lang="en",
                                p_ru=p_ru,
                                p_en=max(p_en, 0.5),
                                rejected_reason="layer1:independent_en_check",
                            )
                            return "", "en"
                        detected_lang = "ru"
                    else:
                        if lang == "en" or (p_en >= 0.25 and p_en >= prob):
                            if hasattr(self.model, "clear_encoded"):
                                self.model.clear_encoded()
                            self.last_metrics = DecodeMetrics(
                                lang_gate_ms=lang_gate_ms,
                                stt_ms=round((perf_counter() - t_start) * 1000),
                                detected_lang="en",
                                p_ru=p_ru,
                                p_en=p_en,
                                rejected_reason="layer1:hide_english",
                            )
                            return "", "en"
                        detected_lang = lang

                options = dict(base_options, language=detected_lang)
                segments, info = self.model.transcribe(audio, **options)
                lang = info.language

                # Apply Layer 1 on transcribe() info when model stub has no separate detect_language().
                if not (mic or reference) and not use_pre_detect:
                    t_gate = perf_counter()
                    prob = float(getattr(info, "language_probability", 0.0) or 0.0)
                    all_probs = getattr(info, "all_language_probs", None)
                    if russian_only:
                        passed, p_ru, p_en, reason = check_language_gate(
                            lang, prob, all_probs, strictness=strictness
                        )
                        lang_gate_ms = round((perf_counter() - t_gate) * 1000)
                        if not passed or self._english_interjection(audio):
                            self.last_metrics = DecodeMetrics(
                                lang_gate_ms=lang_gate_ms,
                                stt_ms=round((perf_counter() - t_start) * 1000),
                                detected_lang=lang,
                                p_ru=p_ru,
                                p_en=p_en,
                                rejected_reason=f"layer1:{reason or 'independent_en_check'}",
                            )
                            return "", "en" if not reason else lang
                    elif hide_english:
                        probs = dict(all_probs or ())
                        p_en = float(probs.get("en", prob if lang == "en" else 0.0))
                        p_ru = float(probs.get("ru", prob if lang == "ru" else 0.0))
                        if lang == "en" or p_en >= 0.25 or self._english_interjection(audio):
                            self.last_metrics = DecodeMetrics(
                                lang_gate_ms=round((perf_counter() - t_gate) * 1000),
                                stt_ms=round((perf_counter() - t_start) * 1000),
                                detected_lang="en",
                                p_ru=p_ru,
                                p_en=p_en,
                                rejected_reason="layer1:hide_english",
                            )
                            return "", "en"

                parts = []
                for seg in segments:
                    check_cancelled(stop)
                    if not is_junk(seg.text, seg.no_speech_prob, seg.compression_ratio):
                        parts.append(seg.text.strip())
                text = " ".join(parts)
                if prime and (
                    len(text) > 25
                    and (text in HOTWORDS or text in PRIMER)
                    or (len(text) > 20 and text == self.previous)
                ):
                    return "", lang

                cyr_ratio = 0.0
                # Layer 2: Post-STT Cyrillic script ratio gate.
                if not (mic or reference) and (russian_only or lang == "ru"):
                    if strictness == "mixed":
                        text = russian_speech(text)
                    passed_cyr, cyr_ratio, cyr_reason = check_cyrillic_ratio(
                        text, strictness=strictness
                    )
                    if not passed_cyr:
                        self.last_metrics = DecodeMetrics(
                            lang_gate_ms=lang_gate_ms,
                            stt_ms=round((perf_counter() - t_start) * 1000),
                            detected_lang=lang,
                            p_ru=p_ru,
                            p_en=p_en,
                            cyrillic_ratio=cyr_ratio,
                            rejected_reason=f"layer2:{cyr_reason}",
                        )
                        _log.info(
                            "[timing] Subtitle dropped by Layer2 CyrillicGate (%s): text=%r",
                            cyr_reason,
                            text[:60],
                        )
                        return "", lang
                    if strictness == "strict":
                        # Also trim any trailing standalone English sentence if mixed punctuation crept in.
                        cleaned_ru = russian_speech(text)
                        if cleaned_ru:
                            text = cleaned_ru

                self.last_metrics = DecodeMetrics(
                    lang_gate_ms=lang_gate_ms,
                    stt_ms=round((perf_counter() - t_start) * 1000),
                    detected_lang=lang,
                    p_ru=p_ru,
                    p_en=p_en,
                    cyrillic_ratio=cyr_ratio,
                )
                return text, lang

            try:
                text, lang = run()
            except (RuntimeError, ValueError, MemoryError, OSError) as exc:
                check_cancelled(stop)
                if self.device == "CPU":
                    raise
                _log.warning("Falling back to CPU: %s", type(exc).__name__)
                self._fallback()
                text, lang = run()
            check_cancelled(stop)
            if not text or is_junk(text):
                return "", lang
            if not mic and not reference and lang == "ru":
                self.last_speech = time.monotonic()
                if final:
                    self.previous = text[-125:]
            return text, lang
